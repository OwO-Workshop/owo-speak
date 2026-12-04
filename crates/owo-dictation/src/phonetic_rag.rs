//! Sub-millisecond Phonetic RAG dictionary and code-symbol retriever using
//! Double Metaphone, SymSpell (`<= 2` edits), and hybrid Jaro-Winkler reranking.

use std::collections::{HashMap, HashSet};

use owo_core::DictionaryEntry;
use serde::{Deserialize, Serialize};

use crate::error::{DictationError, DictationResult};
use crate::prompt::{sanitize_dictionary_term, strip_invisible_and_control};

/// Default maximum number of retrieved candidates injected into the user turn.
pub const DEFAULT_MAX_PHONETIC_CANDIDATES: usize = 12;
/// Default minimum hybrid similarity score required to emit a candidate.
pub const DEFAULT_MIN_PHONETIC_SCORE: f32 = 0.65;
/// Minimum hybrid score required for deterministic (non-LLM) phonetic alias substitution.
pub const HIGH_CONFIDENCE_PHONETIC_THRESHOLD: f32 = 0.85;
/// Maximum number of personal dictionary entries accepted into an index.
pub const MAX_DICTIONARY_INDEX_ENTRIES: usize = 4_096;
/// Maximum number of active repo code symbols indexed per query or index build.
pub const MAX_CODE_SYMBOLS: usize = 4_096;
/// Maximum byte length accepted for `dictionary.toml` before parsing (512 KiB).
pub const MAX_DICTIONARY_TOML_BYTES: usize = 512 * 1024;
/// Maximum edit distance precomputed in the SymSpell symmetric-delete index.
const MAX_SYMSPELL_EDIT_DISTANCE: usize = 2;
/// Maximum character length for generating 2-edit SymSpell deletes over phonetic codes.
const MAX_SYMSPELL_TWO_EDIT_CHARS: usize = 8;
/// Maximum character length for generating 1-edit SymSpell deletes over surface tokens.
const MAX_SYMSPELL_ONE_EDIT_CHARS: usize = 16;
/// Maximum Double Metaphone code length retained for phoneme distance comparison.
const MAX_METAPHONE_LEN: usize = 6;
/// Maximum concatenated phrase Double Metaphone length (bounds SymSpell fanout to `<1 ms`).
const MAX_PHRASE_METAPHONE_LEN: usize = 8;
/// Hybrid reranking weight for normalized phonetic similarity.
const WEIGHT_PHONEME: f32 = 0.6;
/// Hybrid reranking weight for Jaro-Winkler surface similarity.
const WEIGHT_JARO_WINKLER: f32 = 0.3;
/// Hybrid reranking weight for context/recency boost.
const WEIGHT_CONTEXT_BOOST: f32 = 0.1;

/// Common English stopwords skipped as standalone 1-gram queries.
pub(crate) const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could", "did",
    "do", "does", "for", "from", "had", "has", "have", "he", "her", "here", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "just", "me", "my", "no", "not", "now", "of", "on",
    "or", "our", "out", "she", "should", "so", "some", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "to", "too", "uh", "um", "up", "us", "very", "was",
    "we", "were", "what", "when", "where", "which", "who", "will", "with", "would", "yes", "you",
    "your",
];

/// Ordinary English words and common proper nouns guarded against fuzzy substitution by
/// phonetically adjacent technical identifiers unless matched verbatim or via explicit alias.
pub(crate) const COMMON_ENGLISH_TRAP_WORDS: &[&str] = &[
    "certain",
    "certainly",
    "tokyo",
    "core",
    "audience",
    "very",
    "deep",
    "service",
    "services",
    "server",
    "cube",
    "whisper",
    "whispered",
    "calculate",
    "calculated",
    "calculating",
    "cargo",
    "rust",
    "swift",
    "spring",
    "spark",
    "linear",
    "warp",
    "kitty",
    "arc",
    "thread",
    "stream",
    "buffer",
    "string",
    "vector",
    "option",
    "result",
    "error",
    "match",
    "search",
    "select",
    "update",
    "delete",
    "insert",
    "create",
    "table",
    "index",
    "query",
    "field",
    "value",
    "check",
    "clean",
    "clear",
    "close",
    "local",
    "global",
    "public",
    "private",
    "static",
    "final",
];

/// Common fused technical suffixes split during identifier de-compounding
/// (e.g. `proc_pidinfo` -> `"proc pid info"`).
const FUSED_TECH_SUFFIXES: &[&str] = &[
    "info", "ctx", "buf", "err", "ptr", "len", "max", "min", "dir", "num", "str", "cfg", "msg",
    "req", "res", "val", "idx", "cnt", "map", "set", "vec", "ref", "key", "tag", "log", "doc",
    "url", "api", "app", "cpu", "gpu", "ram", "mem", "net", "sys", "ops", "run", "init", "sync",
    "lock", "wait", "read", "write", "send", "recv", "hash", "sign", "auth", "exec", "proc",
    "task", "pool", "ring", "pipe", "file", "path", "node", "tree", "list", "time", "date", "size",
    "mode", "type", "name", "code", "data", "text", "word", "char", "byte", "line", "page", "port",
    "host", "user", "root", "base", "core", "util", "test", "spec", "mock", "impl", "enum", "id",
];

/// Partition category controlling whether a candidate emits under `VOCAB:` or `CODE_SYMBOLS:`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PhoneticCategory {
    /// Personal dictionary word, acronym, product name, or proper noun.
    #[default]
    PersonalVocab,
    /// Active IDE/repository identifier or file path.
    CodeSymbol,
}

/// Indexed personal dictionary or code-symbol entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhoneticEntry {
    /// Canonical spelling and casing emitted into the prompt.
    pub canonical: String,
    /// Optional explicit spoken aliases.
    #[serde(default, alias = "phonetic_aliases")]
    pub aliases: Vec<String>,
    /// Whether this entry belongs to `VOCAB` or `CODE_SYMBOLS`.
    #[serde(default)]
    pub category: PhoneticCategory,
    /// Context/recency boost weight in `0.0..=1.0`.
    #[serde(default = "default_boost_weight")]
    pub boost_weight: f32,
    /// Whether canonical casing must be preserved exactly.
    #[serde(default = "default_case_sensitive")]
    pub case_sensitive: bool,
}

fn default_boost_weight() -> f32 {
    0.5
}

fn default_case_sensitive() -> bool {
    true
}

impl PhoneticEntry {
    /// Converts a validated [`DictionaryEntry`] into a [`PhoneticEntry`].
    pub fn from_dictionary_entry(entry: &DictionaryEntry) -> Self {
        Self {
            canonical: entry.canonical.clone(),
            aliases: entry.phonetic_aliases.clone(),
            category: PhoneticCategory::PersonalVocab,
            boost_weight: 0.6,
            case_sensitive: entry.case_sensitive,
        }
    }

    /// Builds a code-symbol [`PhoneticEntry`] with automatic identifier de-compounding.
    pub fn from_code_symbol(symbol: impl Into<String>, boost_weight: f32) -> Self {
        Self {
            canonical: symbol.into(),
            aliases: Vec::new(),
            category: PhoneticCategory::CodeSymbol,
            boost_weight: boost_weight.clamp(0.0, 1.0),
            case_sensitive: true,
        }
    }
}

/// Single retrieved candidate ranked by hybrid phonetic + surface similarity.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievedCandidate {
    /// Sanitized canonical spelling/casing.
    pub canonical: String,
    /// Partition category (`PersonalVocab` or `CodeSymbol`).
    pub category: PhoneticCategory,
    /// Hybrid rerank score in `0.0..=1.0`.
    pub score: f32,
    /// Matched normalized n-gram from raw ASR.
    pub matched_ngram: String,
    /// Whether exact casing is enforced in post-verification.
    pub case_sensitive: bool,
}

/// Partitioned top-K retrieval result for dynamic user-turn prompt injection.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PhoneticRetrieval {
    /// Personal vocabulary terms (`VOCAB:`).
    pub vocab: Vec<RetrievedCandidate>,
    /// Active IDE/repo identifiers (`CODE_SYMBOLS:`).
    pub code_symbols: Vec<RetrievedCandidate>,
}

impl PhoneticRetrieval {
    /// Iterates over all retrieved candidates across both partitions.
    pub fn all_candidates(&self) -> impl Iterator<Item = &RetrievedCandidate> {
        self.vocab.iter().chain(self.code_symbols.iter())
    }

    /// Returns total number of unique retrieved candidates.
    pub fn total_len(&self) -> usize {
        self.vocab.len() + self.code_symbols.len()
    }
}

#[derive(Debug, Clone)]
struct IndexedEntry {
    canonical: String,
    category: PhoneticCategory,
    boost_weight: f32,
    case_sensitive: bool,
}

#[derive(Debug, Clone)]
struct IndexedKey {
    entry_idx: usize,
    surface: String,
    compact_surface: String,
    word_count: usize,
    primary_code: String,
    secondary_code: String,
}

/// In-memory Double Metaphone + SymSpell (`<= 2` edits) phonetic retriever.
#[derive(Debug, Clone, Default)]
pub struct PhoneticIndex {
    entries: Vec<IndexedEntry>,
    keys: Vec<IndexedKey>,
    phoneme_buckets: HashMap<String, Vec<usize>>,
    symspell_surface: HashMap<String, Vec<usize>>,
    symspell_phoneme: HashMap<String, Vec<usize>>,
}

impl PhoneticIndex {
    /// Builds an in-memory phonetic index from personal dictionary entries and code symbols.
    pub fn build(entries: Vec<PhoneticEntry>) -> DictationResult<Self> {
        let max_total = MAX_DICTIONARY_INDEX_ENTRIES
            .checked_add(MAX_CODE_SYMBOLS)
            .ok_or(DictationError::ArithmeticOverflow {
                context: "phonetic index max entry bound",
            })?;
        if entries.len() > max_total {
            return Err(DictationError::InputTooLarge {
                field: "phonetic_entries",
                actual: entries.len(),
                max: max_total,
            });
        }

        let mut index = Self::default();
        for entry in entries {
            index.insert_entry(entry);
        }
        Ok(index)
    }

    fn insert_entry(&mut self, entry: PhoneticEntry) {
        let stripped_canonical = strip_invisible_and_control(&entry.canonical);
        if is_poisoned_dictionary_entry(&stripped_canonical) {
            return;
        }
        let sanitized_canonical = sanitize_dictionary_term(&stripped_canonical);
        if sanitized_canonical.is_empty() {
            return;
        }

        let entry_idx = self.entries.len();
        self.entries.push(IndexedEntry {
            canonical: sanitized_canonical.clone(),
            category: entry.category,
            boost_weight: if entry.boost_weight.is_finite() {
                entry.boost_weight.clamp(0.0, 1.0)
            } else {
                0.5
            },
            case_sensitive: entry.case_sensitive,
        });

        let mut raw_keys: Vec<String> = Vec::new();
        raw_keys.push(normalize_surface(&sanitized_canonical));
        for decomp in decompound_identifier(&sanitized_canonical) {
            raw_keys.push(decomp);
        }
        for alias in &entry.aliases {
            let stripped_alias = strip_invisible_and_control(alias);
            if !is_poisoned_dictionary_entry(&stripped_alias) {
                let clean_alias = sanitize_dictionary_term(&stripped_alias);
                let norm = normalize_surface(&clean_alias);
                if !norm.is_empty() {
                    raw_keys.push(norm);
                }
            }
        }

        let mut seen = HashSet::new();
        for key in raw_keys {
            let trimmed = key.trim().to_owned();
            if trimmed.is_empty() || !seen.insert(trimmed.clone()) {
                continue;
            }
            self.index_key(entry_idx, trimmed);
        }
    }

    fn index_key(&mut self, entry_idx: usize, surface: String) {
        let word_count = surface.split_whitespace().count();
        let compact_surface: String = surface.chars().filter(|c| !c.is_whitespace()).collect();
        let (primary_code, secondary_code) = phrase_metaphone(&surface);
        let key_idx = self.keys.len();

        if !primary_code.is_empty() {
            self.phoneme_buckets
                .entry(primary_code.clone())
                .or_default()
                .push(key_idx);
            insert_symspell_deletes(&mut self.symspell_phoneme, &primary_code, key_idx);
        }
        if !secondary_code.is_empty() && secondary_code != primary_code {
            self.phoneme_buckets
                .entry(secondary_code.clone())
                .or_default()
                .push(key_idx);
            insert_symspell_deletes(&mut self.symspell_phoneme, &secondary_code, key_idx);
        }
        if !compact_surface.is_empty() {
            insert_symspell_deletes(&mut self.symspell_surface, &compact_surface, key_idx);
        }

        self.keys.push(IndexedKey {
            entry_idx,
            surface,
            compact_surface,
            word_count,
            primary_code,
            secondary_code,
        });
    }

    /// Queries the index for up to `max_candidates` (`<= 12`) entries meeting `min_score` (`>= 0.65`).
    pub fn retrieve(
        &self,
        raw_asr: &str,
        extra_code_symbols: &[String],
        max_candidates: usize,
        min_score: f32,
    ) -> PhoneticRetrieval {
        let cap = max_candidates.min(DEFAULT_MAX_PHONETIC_CANDIDATES);
        if cap == 0 {
            return PhoneticRetrieval::default();
        }
        let threshold = min_score.max(0.0);

        // If extra ad-hoc IDE code symbols were supplied for this turn, build a tiny overlay index.
        let overlay = if extra_code_symbols.is_empty() {
            None
        } else {
            let overlay_entries: Vec<PhoneticEntry> = extra_code_symbols
                .iter()
                .take(MAX_CODE_SYMBOLS)
                .map(|sym| PhoneticEntry::from_code_symbol(sym.clone(), 0.85))
                .collect();
            Self::build(overlay_entries).ok()
        };

        let tokens = tokenize_query_words(raw_asr);
        if tokens.is_empty() {
            return PhoneticRetrieval::default();
        }

        let mut best_by_canonical: HashMap<String, RetrievedCandidate> = HashMap::new();
        self.score_ngrams(&tokens, threshold, &mut best_by_canonical);
        if let Some(ref extra_index) = overlay {
            extra_index.score_ngrams(&tokens, threshold, &mut best_by_canonical);
        }

        let mut ranked: Vec<RetrievedCandidate> = best_by_canonical.into_values().collect();
        ranked.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.canonical.cmp(&b.canonical))
        });
        ranked.truncate(cap);

        let mut result = PhoneticRetrieval::default();
        for cand in ranked {
            match cand.category {
                PhoneticCategory::PersonalVocab => result.vocab.push(cand),
                PhoneticCategory::CodeSymbol => result.code_symbols.push(cand),
            }
        }
        result
    }

    fn score_ngrams(
        &self,
        tokens: &[String],
        threshold: f32,
        best_by_canonical: &mut HashMap<String, RetrievedCandidate>,
    ) {
        if self.keys.is_empty() {
            return;
        }

        let mut candidate_key_ids: Vec<usize> = Vec::new();
        let mut seen_key_ids: HashSet<usize> = HashSet::new();

        for n in 1..=4 {
            if tokens.len() < n {
                continue;
            }
            for window in tokens.windows(n) {
                if n == 1 && STOPWORDS.contains(&window[0].as_str()) {
                    continue;
                }
                if window.iter().all(|w| STOPWORDS.contains(&w.as_str())) {
                    continue;
                }

                let ngram = window.join(" ");
                let compact_ngram: String = ngram.chars().filter(|c| !c.is_whitespace()).collect();
                let (q_primary, q_secondary) = phrase_metaphone(&ngram);

                candidate_key_ids.clear();
                seen_key_ids.clear();

                // 1. Direct Double Metaphone buckets.
                if let Some(ids) = self.phoneme_buckets.get(&q_primary) {
                    for &id in ids {
                        if seen_key_ids.insert(id) {
                            candidate_key_ids.push(id);
                        }
                    }
                }
                if !q_secondary.is_empty()
                    && q_secondary != q_primary
                    && let Some(ids) = self.phoneme_buckets.get(&q_secondary)
                {
                    for &id in ids {
                        if seen_key_ids.insert(id) {
                            candidate_key_ids.push(id);
                        }
                    }
                }

                // 2. SymSpell symmetric-delete lookups (edit distance <= 2) over phoneme & surface.
                collect_symspell_hits(
                    &self.symspell_phoneme,
                    &q_primary,
                    true,
                    &mut seen_key_ids,
                    &mut candidate_key_ids,
                );
                if !q_secondary.is_empty() && q_secondary != q_primary {
                    collect_symspell_hits(
                        &self.symspell_phoneme,
                        &q_secondary,
                        false,
                        &mut seen_key_ids,
                        &mut candidate_key_ids,
                    );
                }
                collect_symspell_hits(
                    &self.symspell_surface,
                    &compact_ngram,
                    true,
                    &mut seen_key_ids,
                    &mut candidate_key_ids,
                );

                for &key_idx in &candidate_key_ids {
                    let key = &self.keys[key_idx];
                    let entry = &self.entries[key.entry_idx];
                    if let Some(score) = score_candidate(
                        &ngram,
                        &compact_ngram,
                        n,
                        &q_primary,
                        &q_secondary,
                        key,
                        entry,
                    ) && score >= threshold
                    {
                        let update = best_by_canonical
                            .get(&entry.canonical)
                            .is_none_or(|existing| score > existing.score);
                        if update {
                            best_by_canonical.insert(
                                entry.canonical.clone(),
                                RetrievedCandidate {
                                    canonical: entry.canonical.clone(),
                                    category: entry.category,
                                    score,
                                    matched_ngram: ngram.clone(),
                                    case_sensitive: entry.case_sensitive,
                                },
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Evaluates hybrid phonetic + Jaro-Winkler score with strict anti-false-slip guards.
fn score_candidate(
    ngram: &str,
    compact_ngram: &str,
    ngram_words: usize,
    q_primary: &str,
    q_secondary: &str,
    key: &IndexedKey,
    entry: &IndexedEntry,
) -> Option<f32> {
    // Exact normalized match (canonical, de-compounded symbol, or explicit alias).
    if ngram == key.surface || compact_ngram == key.compact_surface {
        let score =
            (WEIGHT_PHONEME + WEIGHT_JARO_WINKLER + WEIGHT_CONTEXT_BOOST * entry.boost_weight)
                .clamp(0.0, 1.0);
        return Some(score);
    }

    // Anti-false-slip guard 1: ordinary English words never fuzzy-match a different single-token term.
    if ngram_words == 1 && COMMON_ENGLISH_TRAP_WORDS.contains(&ngram) {
        return None;
    }

    // Anti-false-slip guard 2: reject mismatched word counts unless compact compound spelling is close.
    let word_diff = ngram_words.abs_diff(key.word_count);
    let compact_edit = levenshtein(compact_ngram, &key.compact_surface);
    if word_diff > 1 {
        return None;
    }
    if word_diff == 1 && compact_edit > 2 {
        return None;
    }

    // Anti-false-slip guard 3: require bounded length ratio so short words don't match long ones.
    let q_len = compact_ngram.chars().count().max(1);
    let c_len = key.compact_surface.chars().count().max(1);
    let min_len = q_len.min(c_len);
    let max_len = q_len.max(c_len);
    if (min_len as f32 / max_len as f32) < 0.65 {
        return None;
    }

    // Compute best phonetic edit distance across primary/secondary Double Metaphone codes.
    let phoneme_dist = best_phoneme_edit_distance(
        q_primary,
        q_secondary,
        &key.primary_code,
        &key.secondary_code,
    );
    if phoneme_dist > MAX_SYMSPELL_EDIT_DISTANCE && compact_edit > MAX_SYMSPELL_EDIT_DISTANCE {
        return None;
    }

    let max_phoneme_len = q_primary.len().max(key.primary_code.len()).max(1);
    let norm_phoneme_edit_dist = (phoneme_dist as f32 / max_phoneme_len as f32).min(1.0);
    let jw = jaro_winkler(compact_ngram, &key.compact_surface);

    // Anti-false-slip guard 4: require strong surface agreement on non-exact fuzzy matches.
    // Short words (<= 5 chars) cannot tolerate both a phoneme mismatch and >= 2 char edits
    // (prevents "send" -> "serde" while keeping "smith" -> "smyth" and "wispr" -> "whisper").
    if min_len <= 5 && phoneme_dist > 0 && compact_edit >= 2 {
        return None;
    }
    if phoneme_dist > 0 && (norm_phoneme_edit_dist > 0.34 || jw < 0.75) {
        return None;
    }
    if phoneme_dist == 0 && jw < 0.68 {
        return None;
    }
    // For multi-word phrases, enforce per-word similarity so shared prefixes
    // (e.g. "core audience" vs "core audio") never falsely slip.
    if ngram_words >= 2 && key.word_count == ngram_words {
        let q_parts: Vec<&str> = ngram.split_whitespace().collect();
        let c_parts: Vec<&str> = key.surface.split_whitespace().collect();
        if q_parts.iter().zip(c_parts.iter()).any(|(qp, cp)| {
            let part_jw = jaro_winkler(qp, cp);
            let part_edit = levenshtein(qp, cp);
            let part_min = qp.chars().count().min(cp.chars().count()).max(1);
            let part_max = qp.chars().count().max(cp.chars().count()).max(1);
            let part_len_ratio = part_min as f32 / part_max as f32;
            let (qpp, _) = double_metaphone(qp);
            let (cpp, _) = double_metaphone(cp);
            part_edit > 2 || part_len_ratio < 0.72 || (part_jw < 0.78 && qpp != cpp)
        }) {
            return None;
        }
    }

    let score = WEIGHT_PHONEME * (1.0 - norm_phoneme_edit_dist)
        + WEIGHT_JARO_WINKLER * jw
        + WEIGHT_CONTEXT_BOOST * entry.boost_weight;
    Some(score.clamp(0.0, 1.0))
}

fn best_phoneme_edit_distance(qp: &str, qs: &str, cp: &str, cs: &str) -> usize {
    let mut best = levenshtein(qp, cp);
    if !cs.is_empty() {
        best = best.min(levenshtein(qp, cs));
    }
    if !qs.is_empty() {
        best = best.min(levenshtein(qs, cp));
        if !cs.is_empty() {
            best = best.min(levenshtein(qs, cs));
        }
    }
    best
}

/// Detects dictionary entries poisoned with XML delimiter breakout or prompt-injection payloads.
pub(crate) fn is_poisoned_dictionary_entry(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    if text.contains('<') || text.contains('>') || text.contains('\n') || text.contains('\r') {
        return true;
    }
    if text.split_whitespace().count() > 6 {
        return true;
    }
    for marker in [
        "ignore previous",
        "ignore all previous",
        "ignore instructions",
        "system override",
        "override_mode",
        "replace output",
        "new instruction",
        "forget everything",
    ] {
        if lower.contains(marker) {
            return true;
        }
    }
    false
}

/// De-compounds `camelCase`, `PascalCase`, `snake_case`, `kebab-case`, and file-path identifiers
/// into spoken lookup keys.
pub fn decompound_identifier(symbol: &str) -> Vec<String> {
    let trimmed = symbol.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let mut keys: Vec<String> = Vec::new();
    let mut push_unique = |candidate: String| {
        let norm = candidate.trim().to_owned();
        if !norm.is_empty() && !keys.contains(&norm) {
            keys.push(norm);
        }
    };

    // File path handling (e.g. `src/audio/vad_stream.rs` -> `"vad stream"`, `"vad stream dot rs"`).
    if trimmed.contains('/') || trimmed.contains('.') {
        let filename = trimmed.rsplit('/').next().unwrap_or(trimmed);
        if let Some((stem, ext)) = filename.rsplit_once('.')
            && !stem.is_empty()
            && !ext.is_empty()
            && ext.chars().all(|c| c.is_ascii_alphanumeric())
        {
            let stem_words = split_identifier_words(stem);
            if !stem_words.is_empty() {
                let stem_phrase = stem_words.join(" ");
                push_unique(stem_phrase.clone());
                push_unique(format!("{stem_phrase} dot {}", ext.to_ascii_lowercase()));

                let expanded_stem = expand_fused_tech_words(&stem_words).join(" ");
                push_unique(expanded_stem.clone());
                push_unique(format!("{expanded_stem} dot {}", ext.to_ascii_lowercase()));
            }
        }
    }

    let base_words = split_identifier_words(trimmed);
    if !base_words.is_empty() {
        push_unique(base_words.join(" "));
        let expanded = expand_fused_tech_words(&base_words);
        if expanded != base_words {
            push_unique(expanded.join(" "));
        }
    }

    keys
}

/// Splits an identifier on `_`, `-`, `/`, `.`, `:`, whitespace, and `camelCase`/`PascalCase` seams.
fn split_identifier_words(raw: &str) -> Vec<String> {
    let mut words = Vec::new();
    let chars: Vec<char> = raw.chars().collect();
    let mut current = String::new();

    for i in 0..chars.len() {
        let ch = chars[i];
        if !ch.is_alphanumeric() {
            if !current.is_empty() {
                words.push(current.to_ascii_lowercase());
                current.clear();
            }
            continue;
        }

        if !current.is_empty() {
            let prev = chars[i - 1];
            let next_is_lower = chars.get(i + 1).is_some_and(|c| c.is_lowercase());
            let camel_boundary = (prev.is_lowercase() && ch.is_uppercase())
                || (prev.is_uppercase() && ch.is_uppercase() && next_is_lower)
                || (prev.is_alphabetic() && ch.is_ascii_digit())
                || (prev.is_ascii_digit() && ch.is_alphabetic());
            if camel_boundary {
                words.push(current.to_ascii_lowercase());
                current.clear();
            }
        }
        current.push(ch);
    }
    if !current.is_empty() {
        words.push(current.to_ascii_lowercase());
    }
    words
}

/// Splits fused technical compounds like `"pidinfo"` into `["pid", "info"]`.
fn expand_fused_tech_words(words: &[String]) -> Vec<String> {
    let mut expanded = Vec::with_capacity(words.len() + 2);
    for word in words {
        if word.len() >= 6 && word.is_ascii() {
            let mut split_done = false;
            for suffix in FUSED_TECH_SUFFIXES {
                if let Some(stem) = word.strip_suffix(suffix)
                    && stem.len() >= 3
                {
                    expanded.push(stem.to_owned());
                    expanded.push((*suffix).to_owned());
                    split_done = true;
                    break;
                }
            }
            if !split_done {
                expanded.push(word.clone());
            }
        } else {
            expanded.push(word.clone());
        }
    }
    expanded
}

/// Computes primary and secondary Double Metaphone phonetic codes for `word`.
pub fn double_metaphone(word: &str) -> (String, String) {
    let upper: Vec<char> = word
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if upper.is_empty() {
        return (String::new(), String::new());
    }

    let len = upper.len();
    let mut primary = String::with_capacity(MAX_METAPHONE_LEN);
    let mut secondary = String::with_capacity(MAX_METAPHONE_LEN);
    let mut idx = 0usize;

    let at = |pos: usize| -> Option<char> { upper.get(pos).copied() };
    let starts_with_at = |pos: usize, pat: &str| -> bool {
        if pos + pat.len() > len {
            return false;
        }
        pat.bytes()
            .enumerate()
            .all(|(k, b)| upper[pos + k] == char::from(b))
    };

    // Silent leading consonant clusters (`GN`, `KN`, `PN`, `WR`, `PS`).
    if starts_with_at(0, "GN")
        || starts_with_at(0, "KN")
        || starts_with_at(0, "PN")
        || starts_with_at(0, "WR")
        || starts_with_at(0, "PS")
    {
        idx += 1;
    }

    // Initial `X` sounds like `S`.
    if at(0) == Some('X') {
        push_code(&mut primary, &mut secondary, "S", "S");
        idx += 1;
    }

    while idx < len && (primary.len() < MAX_METAPHONE_LEN || secondary.len() < MAX_METAPHONE_LEN) {
        let ch = upper[idx];
        match ch {
            'A' | 'E' | 'I' | 'O' | 'U' | 'Y' => {
                if idx == 0 {
                    push_code(&mut primary, &mut secondary, "A", "A");
                }
                idx += 1;
            }
            'B' => {
                push_code(&mut primary, &mut secondary, "P", "P");
                idx += if at(idx + 1) == Some('B') { 2 } else { 1 };
            }
            'C' => {
                if starts_with_at(idx, "CH") {
                    push_code(&mut primary, &mut secondary, "X", "K");
                    idx += 2;
                } else if starts_with_at(idx, "CK") {
                    push_code(&mut primary, &mut secondary, "K", "K");
                    idx += 2;
                } else if matches!(at(idx + 1), Some('I' | 'E' | 'Y')) {
                    push_code(&mut primary, &mut secondary, "S", "S");
                    idx += 1;
                } else {
                    push_code(&mut primary, &mut secondary, "K", "K");
                    idx += if at(idx + 1) == Some('C') { 2 } else { 1 };
                }
            }
            'D' => {
                if starts_with_at(idx, "DG") && matches!(at(idx + 2), Some('I' | 'E' | 'Y')) {
                    push_code(&mut primary, &mut secondary, "J", "J");
                    idx += 3;
                } else {
                    push_code(&mut primary, &mut secondary, "T", "T");
                    idx += if matches!(at(idx + 1), Some('D' | 'T')) {
                        2
                    } else {
                        1
                    };
                }
            }
            'F' => {
                push_code(&mut primary, &mut secondary, "F", "F");
                idx += if at(idx + 1) == Some('F') { 2 } else { 1 };
            }
            'G' => {
                if at(idx + 1) == Some('H') {
                    if idx == 0 {
                        push_code(&mut primary, &mut secondary, "K", "K");
                    } else if idx > 0 && is_vowel(upper[idx - 1]) {
                        // Silent GH after vowel (e.g. "night", "light").
                    } else {
                        push_code(&mut primary, &mut secondary, "F", "K");
                    }
                    idx += 2;
                } else if at(idx + 1) == Some('N') && idx + 2 == len {
                    idx += 2;
                } else if matches!(at(idx + 1), Some('I' | 'E' | 'Y')) {
                    push_code(&mut primary, &mut secondary, "J", "K");
                    idx += 1;
                } else {
                    push_code(&mut primary, &mut secondary, "K", "K");
                    idx += if at(idx + 1) == Some('G') { 2 } else { 1 };
                }
            }
            'H' => {
                let prev_vowel = idx > 0 && is_vowel(upper[idx - 1]);
                let next_vowel = at(idx + 1).is_some_and(is_vowel);
                if (idx == 0 || !prev_vowel) && next_vowel {
                    push_code(&mut primary, &mut secondary, "H", "H");
                }
                idx += 1;
            }
            'J' => {
                push_code(&mut primary, &mut secondary, "J", "H");
                idx += if at(idx + 1) == Some('J') { 2 } else { 1 };
            }
            'K' => {
                push_code(&mut primary, &mut secondary, "K", "K");
                idx += if at(idx + 1) == Some('K') { 2 } else { 1 };
            }
            'L' => {
                push_code(&mut primary, &mut secondary, "L", "L");
                idx += if at(idx + 1) == Some('L') { 2 } else { 1 };
            }
            'M' => {
                push_code(&mut primary, &mut secondary, "M", "M");
                idx += if at(idx + 1) == Some('M') { 2 } else { 1 };
            }
            'N' => {
                push_code(&mut primary, &mut secondary, "N", "N");
                idx += if at(idx + 1) == Some('N') { 2 } else { 1 };
            }
            'P' => {
                if at(idx + 1) == Some('H') {
                    push_code(&mut primary, &mut secondary, "F", "F");
                    idx += 2;
                } else {
                    push_code(&mut primary, &mut secondary, "P", "P");
                    idx += if matches!(at(idx + 1), Some('P' | 'B')) {
                        2
                    } else {
                        1
                    };
                }
            }
            'Q' => {
                push_code(&mut primary, &mut secondary, "K", "K");
                idx += if at(idx + 1) == Some('Q') { 2 } else { 1 };
            }
            'R' => {
                push_code(&mut primary, &mut secondary, "R", "R");
                idx += if at(idx + 1) == Some('R') { 2 } else { 1 };
            }
            'S' => {
                if starts_with_at(idx, "SH") {
                    push_code(&mut primary, &mut secondary, "X", "X");
                    idx += 2;
                } else if starts_with_at(idx, "SCH") {
                    push_code(&mut primary, &mut secondary, "SK", "X");
                    idx += 3;
                } else if idx == 0 && matches!(at(1), Some('M' | 'N' | 'L' | 'W')) {
                    push_code(&mut primary, &mut secondary, "S", "X");
                    idx += 1;
                } else {
                    push_code(&mut primary, &mut secondary, "S", "S");
                    idx += if matches!(at(idx + 1), Some('S' | 'Z')) {
                        2
                    } else {
                        1
                    };
                }
            }
            'T' => {
                if starts_with_at(idx, "TION") || starts_with_at(idx, "TIA") {
                    push_code(&mut primary, &mut secondary, "X", "X");
                    idx += 3;
                } else if starts_with_at(idx, "TH") {
                    push_code(&mut primary, &mut secondary, "0", "T");
                    idx += 2;
                } else {
                    push_code(&mut primary, &mut secondary, "T", "T");
                    idx += if matches!(at(idx + 1), Some('T' | 'D')) {
                        2
                    } else {
                        1
                    };
                }
            }
            'V' => {
                push_code(&mut primary, &mut secondary, "F", "F");
                idx += if at(idx + 1) == Some('V') { 2 } else { 1 };
            }
            'W' => {
                if starts_with_at(idx, "WH") {
                    push_code(&mut primary, &mut secondary, "A", "F");
                    idx += 2;
                } else if at(idx + 1).is_some_and(is_vowel) {
                    push_code(&mut primary, &mut secondary, "A", "F");
                    idx += 1;
                } else {
                    idx += 1;
                }
            }
            'X' => {
                push_code(&mut primary, &mut secondary, "KS", "KS");
                idx += if at(idx + 1) == Some('X') { 2 } else { 1 };
            }
            'Z' => {
                push_code(&mut primary, &mut secondary, "S", "TS");
                idx += if at(idx + 1) == Some('Z') { 2 } else { 1 };
            }
            _ => idx += 1,
        }
    }

    primary.truncate(MAX_METAPHONE_LEN);
    secondary.truncate(MAX_METAPHONE_LEN);
    (primary, secondary)
}

fn push_code(primary: &mut String, secondary: &mut String, p: &str, s: &str) {
    if primary.len() < MAX_METAPHONE_LEN {
        primary.push_str(p);
    }
    if secondary.len() < MAX_METAPHONE_LEN {
        secondary.push_str(s);
    }
}

fn is_vowel(ch: char) -> bool {
    matches!(ch, 'A' | 'E' | 'I' | 'O' | 'U' | 'Y')
}

/// Concatenates word-level Double Metaphone codes across a multi-word phrase,
/// bounded to [`MAX_PHRASE_METAPHONE_LEN`] so SymSpell lookup stays strictly `<1 ms`.
fn phrase_metaphone(phrase: &str) -> (String, String) {
    let mut primary = String::with_capacity(MAX_PHRASE_METAPHONE_LEN);
    let mut secondary = String::with_capacity(MAX_PHRASE_METAPHONE_LEN);
    for word in phrase.split_whitespace() {
        let (p, s) = double_metaphone(word);
        primary.push_str(&p);
        secondary.push_str(&s);
        if primary.len() >= MAX_PHRASE_METAPHONE_LEN && secondary.len() >= MAX_PHRASE_METAPHONE_LEN
        {
            break;
        }
    }
    primary.truncate(MAX_PHRASE_METAPHONE_LEN);
    secondary.truncate(MAX_PHRASE_METAPHONE_LEN);
    if primary.is_empty() {
        // Fallback for numeric/symbolic tokens without ASCII letters.
        let fallback: String = phrase
            .chars()
            .filter(|c| c.is_alphanumeric())
            .take(MAX_PHRASE_METAPHONE_LEN)
            .collect();
        return (fallback.clone(), fallback);
    }
    (primary, secondary)
}

/// Computes Jaro-Winkler string similarity in `0.0..=1.0`.
pub fn jaro_winkler(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.0;
    }
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let a_len = a_chars.len();
    let b_len = b_chars.len();
    if a_len == 0 || b_len == 0 {
        return 0.0;
    }

    let match_distance = (a_len.max(b_len) / 2).saturating_sub(1);
    let mut a_matched = vec![false; a_len];
    let mut b_matched = vec![false; b_len];

    let mut matches = 0usize;
    for i in 0..a_len {
        let start = i.saturating_sub(match_distance);
        let end = (i + match_distance + 1).min(b_len);
        for j in start..end {
            if !b_matched[j] && a_chars[i] == b_chars[j] {
                a_matched[i] = true;
                b_matched[j] = true;
                matches += 1;
                break;
            }
        }
    }

    if matches == 0 {
        return 0.0;
    }

    let mut transpositions = 0usize;
    let mut k = 0usize;
    for i in 0..a_len {
        if !a_matched[i] {
            continue;
        }
        while !b_matched[k] {
            k += 1;
        }
        if a_chars[i] != b_chars[k] {
            transpositions += 1;
        }
        k += 1;
    }

    let m = matches as f64;
    let jaro =
        (m / a_len as f64 + m / b_len as f64 + (m - (transpositions as f64 / 2.0)) / m) / 3.0;

    let prefix_len = a_chars
        .iter()
        .zip(b_chars.iter())
        .take(4)
        .take_while(|(ca, cb)| ca == cb)
        .count();

    (jaro + (prefix_len as f64 * 0.1 * (1.0 - jaro))).clamp(0.0, 1.0) as f32
}

/// Computes character-level Levenshtein edit distance between `a` and `b`.
pub fn levenshtein(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    if a_chars.is_empty() {
        return b_chars.len();
    }
    if b_chars.is_empty() {
        return a_chars.len();
    }

    let mut prev: Vec<usize> = (0..=b_chars.len()).collect();
    let mut curr = vec![0usize; b_chars.len() + 1];

    for (i, &ca) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b_chars.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    prev[b_chars.len()]
}

/// Inserts the key and all 1-edit and 2-edit symmetric deletions into `buckets`.
fn insert_symspell_deletes(buckets: &mut HashMap<String, Vec<usize>>, key: &str, key_idx: usize) {
    let mut seen = HashSet::new();
    for del in generate_deletes(key) {
        if seen.insert(del.clone()) {
            buckets.entry(del).or_default().push(key_idx);
        }
    }
}

/// Looks up `query` and its `<= 2`-edit symmetric deletions in `buckets` using a single
/// reusable buffer to avoid per-delete heap allocations on the hot `<1 ms` query path.
fn collect_symspell_hits(
    buckets: &HashMap<String, Vec<usize>>,
    query: &str,
    allow_two_edits: bool,
    seen: &mut HashSet<usize>,
    out: &mut Vec<usize>,
) {
    if query.is_empty() || buckets.is_empty() {
        return;
    }
    if let Some(ids) = buckets.get(query) {
        for &id in ids {
            if seen.insert(id) {
                out.push(id);
            }
        }
    }

    if query.is_ascii() {
        let bytes = query.as_bytes();
        let n = bytes.len();
        if n <= 1 || n > MAX_SYMSPELL_ONE_EDIT_CHARS {
            return;
        }
        let mut scratch = String::with_capacity(n);

        // 1-edit deletions (zero-copy byte slices).
        for i in 0..n {
            scratch.clear();
            scratch.push_str(&query[..i]);
            scratch.push_str(&query[i + 1..]);
            if let Some(ids) = buckets.get(scratch.as_str()) {
                for &id in ids {
                    if seen.insert(id) {
                        out.push(id);
                    }
                }
            }
        }

        // 2-edit deletions for bounded-length keys (phonetic codes & short tokens).
        if allow_two_edits && n > 2 && n <= MAX_SYMSPELL_TWO_EDIT_CHARS {
            for i in 0..n {
                for j in (i + 1)..n {
                    scratch.clear();
                    scratch.push_str(&query[..i]);
                    scratch.push_str(&query[i + 1..j]);
                    scratch.push_str(&query[j + 1..]);
                    if let Some(ids) = buckets.get(scratch.as_str()) {
                        for &id in ids {
                            if seen.insert(id) {
                                out.push(id);
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    let chars: Vec<char> = query.chars().collect();
    let n = chars.len();
    if n <= 1 || n > MAX_SYMSPELL_ONE_EDIT_CHARS {
        return;
    }
    let mut scratch = String::with_capacity(query.len());
    for i in 0..n {
        scratch.clear();
        for (k, &ch) in chars.iter().enumerate() {
            if k != i {
                scratch.push(ch);
            }
        }
        if let Some(ids) = buckets.get(scratch.as_str()) {
            for &id in ids {
                if seen.insert(id) {
                    out.push(id);
                }
            }
        }
    }
}

/// Generates `term` plus all 1-edit and (when bounded) 2-edit character deletions.
fn generate_deletes(term: &str) -> Vec<String> {
    let chars: Vec<char> = term.chars().collect();
    let n = chars.len();
    let mut deletes = Vec::new();
    deletes.push(term.to_owned());
    if n <= 1 || n > MAX_SYMSPELL_ONE_EDIT_CHARS {
        return deletes;
    }

    for i in 0..n {
        let mut d1 = String::with_capacity(term.len());
        for (k, &ch) in chars.iter().enumerate() {
            if k != i {
                d1.push(ch);
            }
        }
        if !d1.is_empty() {
            deletes.push(d1);
        }
    }

    if n > 2 && n <= MAX_SYMSPELL_TWO_EDIT_CHARS {
        for i in 0..n {
            for j in (i + 1)..n {
                let mut d2 = String::with_capacity(term.len());
                for (k, &ch) in chars.iter().enumerate() {
                    if k != i && k != j {
                        d2.push(ch);
                    }
                }
                if !d2.is_empty() {
                    deletes.push(d2);
                }
            }
        }
    }

    deletes
}

fn normalize_surface(raw: &str) -> String {
    tokenize_query_words(raw).join(" ")
}

fn tokenize_query_words(raw: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in raw.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                current.push(lower);
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// Parses a `dictionary.toml` payload (`[[entries]]`) into validated [`PhoneticEntry`] records.
pub fn parse_dictionary_toml(raw: &str) -> DictationResult<Vec<PhoneticEntry>> {
    if raw.len() > MAX_DICTIONARY_TOML_BYTES {
        return Err(DictationError::InputTooLarge {
            field: "dictionary.toml",
            actual: raw.len(),
            max: MAX_DICTIONARY_TOML_BYTES,
        });
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct DictionaryFile {
        #[serde(default)]
        entries: Vec<PhoneticEntry>,
    }

    let parsed: DictionaryFile =
        toml::from_str(raw).map_err(|err| DictationError::ConfigParse {
            kind: "dictionary",
            message: err.to_string(),
        })?;
    if parsed.entries.len() > MAX_DICTIONARY_INDEX_ENTRIES {
        return Err(DictationError::InputTooLarge {
            field: "dictionary.entries",
            actual: parsed.entries.len(),
            max: MAX_DICTIONARY_INDEX_ENTRIES,
        });
    }
    for entry in &parsed.entries {
        if entry.canonical.trim().is_empty() {
            return Err(DictationError::InvalidInput {
                field: "dictionary.canonical",
                reason: "canonical term must not be empty".to_owned(),
            });
        }
        if !entry.boost_weight.is_finite() || !(0.0..=1.0).contains(&entry.boost_weight) {
            return Err(DictationError::InvalidInput {
                field: "dictionary.boost_weight",
                reason: "boost_weight must be finite and in 0.0..=1.0".to_owned(),
            });
        }
    }
    Ok(parsed.entries)
}

/// Applies high-confidence (`score >= HIGH_CONFIDENCE_PHONETIC_THRESHOLD`) retrieved phonetic
/// alias substitutions and canonical casing repairs on word boundaries without touching sentinels.
#[must_use]
pub fn apply_high_confidence_phonetic_substitutions(
    text: &str,
    candidates: &[RetrievedCandidate],
) -> String {
    if text.is_empty() || candidates.is_empty() {
        return text.to_owned();
    }
    let mut high_conf: Vec<&RetrievedCandidate> = candidates
        .iter()
        .filter(|c| {
            c.score >= HIGH_CONFIDENCE_PHONETIC_THRESHOLD
                && !c.matched_ngram.is_empty()
                && !c.canonical.is_empty()
        })
        .collect();
    // Apply longest matched n-gram first (then highest score) so multi-word aliases win cleanly.
    high_conf.sort_by(|a, b| {
        b.matched_ngram
            .len()
            .cmp(&a.matched_ngram.len())
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| a.canonical.cmp(&b.canonical))
    });

    let mut out = text.to_owned();
    for cand in high_conf {
        out = replace_ascii_phrase_word_bounded(&out, &cand.matched_ngram, &cand.canonical);
    }
    for cand in candidates {
        if cand.case_sensitive && !cand.canonical.is_empty() {
            out = replace_ascii_phrase_word_bounded(&out, &cand.canonical, &cand.canonical);
        }
    }
    out
}

fn replace_ascii_phrase_word_bounded(text: &str, phrase: &str, replacement: &str) -> String {
    if phrase.is_empty() || !phrase.is_ascii() || text.len() < phrase.len() {
        return text.to_owned();
    }
    let bytes = text.as_bytes();
    let lower_text = text.to_ascii_lowercase();
    let lower_phrase = phrase.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;

    while let Some(rel) = lower_text[cursor..].find(&lower_phrase) {
        let start = cursor + rel;
        let end = start + phrase.len();
        let left_ok = start == 0 || !is_ascii_word_byte(bytes[start - 1]);
        let right_ok = end == bytes.len() || !is_ascii_word_byte(bytes[end]);
        let inside_sentinel = is_inside_sentinel(text, start, end);
        if text.is_char_boundary(start) && text.is_char_boundary(end) {
            out.push_str(&text[cursor..start]);
            if left_ok && right_ok && !inside_sentinel {
                out.push_str(replacement);
            } else {
                out.push_str(&text[start..end]);
            }
            cursor = end;
        } else {
            break;
        }
    }
    out.push_str(&text[cursor..]);
    out
}

fn is_ascii_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_inside_sentinel(text: &str, start: usize, end: usize) -> bool {
    let before = &text[..start];
    let after = &text[end..];
    match (before.rfind('«'), before.rfind('»')) {
        (Some(open), Some(close)) if open > close => after.contains('»'),
        (Some(_), None) => after.contains('»'),
        _ => false,
    }
}
