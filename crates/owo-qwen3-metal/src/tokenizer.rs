//! Pure-Rust byte-level BPE tokenizer for Qwen3 (`tokenizer.json`) with zero C/C++ or network
//! dependencies.
//!
//! Supports standard HuggingFace `tokenizer.json` bundles produced by `Qwen/Qwen3-0.6B`,
//! `Qwen/Qwen3-1.7B`, and `mlx-community/Qwen3-*-4bit`, including:
//! - Atomic longest-first special-token splitting (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`,
//!   `<think>`, `</think>`, and any `added_tokens` marked `special: true`).
//! - Qwen2/Qwen3 regex pre-tokenization with linear-time lookahead-equivalent whitespace handling.
//! - Exact GPT-2 byte-to-Unicode bijection and BPE merge-rank encoding.
//! - Both string (`"a b"`) and pair (`["a", "b"]`) `model.merges` JSON representations.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::OnceLock;

use owo_core::validate_safe_subpath;
use owo_llm::{LlmError, LlmResult};
use regex::Regex;
use serde::Deserialize;
use zeroize::Zeroizing;

use crate::engine::Qwen3Tokenizer;
use crate::error::{MetalEngineError, MetalResult};

/// Maximum `tokenizer.json` file size admitted (`32 MiB`).
pub const MAX_TOKENIZER_JSON_BYTES: u64 = 32 * 1024 * 1024;

/// Default Qwen3 `<|endoftext|>` token ID.
pub const QWEN3_ENDOFTEXT_ID: u32 = 151_643;
/// Default Qwen3 `<|im_start|>` token ID.
pub const QWEN3_IM_START_ID: u32 = 151_644;
/// Default Qwen3 `<|im_end|>` token ID.
pub const QWEN3_IM_END_ID: u32 = 151_645;

/// Special token literals that must always be tokenized atomically when present in the vocab.
const ATOMIC_SPECIAL_LITERALS: &[&str] = &[
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
];

/// Qwen2/Qwen3 GPT-2 pre-tokenization pattern (Rust `regex` compatible; `\s+(?!\S)` is handled
/// deterministically in [`pretokenize_qwen3`] without backtracking).
const QWEN3_PRETOKENIZE_PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?\p{L}+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+",
);

fn qwen3_pretokenize_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(QWEN3_PRETOKENIZE_PATTERN).ok())
        .as_ref()
}

/// Builds the canonical GPT-2 byte-to-Unicode table (`[u8; 256] -> char`) and its inverse.
fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for b in 33_u8..=126 {
        is_direct[b as usize] = true;
    }
    for b in 161_u8..=172 {
        is_direct[b as usize] = true;
    }
    for b in 174_u8..=255 {
        is_direct[b as usize] = true;
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut extra_codepoint: u32 = 256;

    for b in 0_u8..=255 {
        let ch = if is_direct[b as usize] {
            char::from(b)
        } else {
            let mapped = char::from_u32(extra_codepoint).unwrap_or('\u{FFFD}');
            extra_codepoint += 1;
            mapped
        };
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }

    (byte_to_char, char_to_byte)
}

#[derive(Debug, Deserialize)]
struct TokenizerJson {
    #[serde(default)]
    added_tokens: Vec<AddedTokenJson>,
    model: BpeModelJson,
}

#[derive(Debug, Deserialize)]
struct AddedTokenJson {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
struct BpeModelJson {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<MergeEntryJson>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MergeEntryJson {
    Pair(String, String),
    SpaceDelimited(String),
}

/// Pure-Rust Qwen3 byte-level BPE tokenizer loaded from a HuggingFace `tokenizer.json` file.
#[derive(Debug, Clone)]
pub struct Qwen3BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_piece: Vec<Option<String>>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    special_id_to_literal: HashMap<u32, String>,
    eos_ids: Vec<u32>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    vocab_size: usize,
}

impl Qwen3BpeTokenizer {
    /// Loads and validates a `tokenizer.json` strictly inside `model_root` (`O_NOFOLLOW`, bounded
    /// file size `<= MAX_TOKENIZER_JSON_BYTES`).
    pub fn load(model_root: &Path, relative_path: &Path, vocab_size: usize) -> MetalResult<Self> {
        let canonical = validate_safe_subpath(model_root, relative_path)?;
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&canonical)
            .map_err(|source| MetalEngineError::Io {
                context: "open tokenizer.json",
                source,
            })?;
        let meta = file.metadata().map_err(|source| MetalEngineError::Io {
            context: "stat tokenizer.json",
            source,
        })?;
        if !meta.is_file() {
            return Err(MetalEngineError::InvalidConfig {
                field: "tokenizer.json",
                reason: "tokenizer path is not a regular file".to_owned(),
            });
        }
        if meta.len() > MAX_TOKENIZER_JSON_BYTES {
            return Err(MetalEngineError::InvalidConfig {
                field: "tokenizer.json",
                reason: format!(
                    "tokenizer.json size {} exceeds limit {MAX_TOKENIZER_JSON_BYTES}",
                    meta.len()
                ),
            });
        }

        let mut bytes = Vec::with_capacity(meta.len() as usize);
        file.take(MAX_TOKENIZER_JSON_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|source| MetalEngineError::Io {
                context: "read tokenizer.json",
                source,
            })?;
        if (bytes.len() as u64) > MAX_TOKENIZER_JSON_BYTES {
            return Err(MetalEngineError::InvalidConfig {
                field: "tokenizer.json",
                reason: format!("tokenizer.json exceeded limit {MAX_TOKENIZER_JSON_BYTES}"),
            });
        }
        Self::from_json_bytes(&bytes, vocab_size)
    }

    /// Parses a HuggingFace `tokenizer.json` payload into a validated [`Qwen3BpeTokenizer`].
    pub fn from_json_bytes(bytes: &[u8], vocab_size: usize) -> MetalResult<Self> {
        if vocab_size == 0 {
            return Err(MetalEngineError::InvalidConfig {
                field: "vocab_size",
                reason: "tokenizer vocab_size must be >= 1".to_owned(),
            });
        }
        let parsed: TokenizerJson =
            serde_json::from_slice(bytes).map_err(|err| MetalEngineError::InvalidConfig {
                field: "tokenizer.json",
                reason: format!("JSON parse failed: {err}"),
            })?;

        if parsed.model.vocab.is_empty() {
            return Err(MetalEngineError::InvalidConfig {
                field: "tokenizer.model.vocab",
                reason: "tokenizer vocabulary must be non-empty".to_owned(),
            });
        }

        let mut id_to_piece: Vec<Option<String>> = vec![None; vocab_size];
        for (piece, &id) in &parsed.model.vocab {
            let idx = id as usize;
            if idx >= vocab_size {
                return Err(MetalEngineError::TokenOutOfBounds {
                    token_id: id,
                    vocab_size,
                });
            }
            id_to_piece[idx] = Some(piece.clone());
        }

        let mut merges = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            let (left, right) = match entry {
                MergeEntryJson::Pair(a, b) => (a, b),
                MergeEntryJson::SpaceDelimited(line) => {
                    let Some((a, b)) = line.split_once(' ') else {
                        return Err(MetalEngineError::InvalidConfig {
                            field: "tokenizer.model.merges",
                            reason: format!("malformed merge rule at rank {rank}"),
                        });
                    };
                    (a.to_owned(), b.to_owned())
                }
            };
            merges.entry((left, right)).or_insert(rank);
        }

        let mut special_map: HashMap<String, u32> = HashMap::new();
        let mut special_id_to_literal: HashMap<u32, String> = HashMap::new();
        for tok in parsed.added_tokens {
            let idx = tok.id as usize;
            if idx >= vocab_size {
                return Err(MetalEngineError::TokenOutOfBounds {
                    token_id: tok.id,
                    vocab_size,
                });
            }
            if id_to_piece[idx].is_none() {
                id_to_piece[idx] = Some(tok.content.clone());
            }
            if tok.special || ATOMIC_SPECIAL_LITERALS.contains(&tok.content.as_str()) {
                special_map.insert(tok.content.clone(), tok.id);
                special_id_to_literal.insert(tok.id, tok.content);
            }
        }

        // Also ensure canonical Qwen3 control literals present in `model.vocab` are split atomically.
        for &lit in ATOMIC_SPECIAL_LITERALS {
            if let Some(&id) = parsed.model.vocab.get(lit) {
                special_map.entry(lit.to_owned()).or_insert(id);
                special_id_to_literal
                    .entry(id)
                    .or_insert_with(|| lit.to_owned());
            }
        }

        let mut special_tokens: Vec<(String, u32)> = special_map.into_iter().collect();
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let mut eos_ids = Vec::new();
        for eos_lit in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(&(_, id)) = special_tokens.iter().find(|(s, _)| s == eos_lit)
                && !eos_ids.contains(&id)
            {
                eos_ids.push(id);
            }
        }
        if eos_ids.is_empty() {
            for default_id in [QWEN3_IM_END_ID, QWEN3_ENDOFTEXT_ID] {
                if (default_id as usize) < vocab_size && !eos_ids.contains(&default_id) {
                    eos_ids.push(default_id);
                }
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();

        Ok(Self {
            vocab: parsed.model.vocab,
            id_to_piece,
            merges,
            special_tokens,
            special_id_to_literal,
            eos_ids,
            byte_to_char,
            char_to_byte,
            vocab_size,
        })
    }

    /// Returns the validated vocabulary capacity.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Looks up a special token ID by exact literal (for example `"<|im_start|>"`).
    #[must_use]
    pub fn special_token_id(&self, literal: &str) -> Option<u32> {
        self.special_tokens
            .iter()
            .find(|(lit, _)| lit == literal)
            .map(|(_, id)| *id)
    }

    /// Encodes a single pre-tokenized UTF-8 chunk via GPT-2 byte-level BPE.
    fn encode_bpe_piece(&self, piece: &str, out: &mut Vec<u32>) -> LlmResult<()> {
        if piece.is_empty() {
            return Ok(());
        }
        let mut symbols: Vec<String> = piece
            .bytes()
            .map(|b| self.byte_to_char[b as usize].to_string())
            .collect();

        // Fast path: whole mapped string is directly in vocab (common for single-token words).
        if symbols.len() > 1 {
            let whole: String = symbols.iter().map(String::as_str).collect();
            if let Some(&id) = self.vocab.get(&whole) {
                out.push(id);
                return Ok(());
            }
        }

        while symbols.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;

            for pair in symbols.windows(2) {
                if let Some(&rank) = self.merges.get(&(pair[0].clone(), pair[1].clone()))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = Some((pair[0].clone(), pair[1].clone()));
                }
            }

            let Some((left, right)) = best_pair else {
                break;
            };

            let mut merged = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == left && symbols[i + 1] == right {
                    let mut combined = String::with_capacity(left.len() + right.len());
                    combined.push_str(&left);
                    combined.push_str(&right);
                    merged.push(combined);
                    i += 2;
                } else {
                    merged.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = merged;
        }

        for sym in symbols {
            if let Some(&id) = self.vocab.get(&sym) {
                out.push(id);
            } else {
                // Fallback to individual byte symbols if a merged piece is absent from a partial vocab.
                for ch in sym.chars() {
                    let single = ch.to_string();
                    let Some(&id) = self.vocab.get(&single) else {
                        return Err(LlmError::InferenceFailed {
                            context: "qwen3 bpe encode",
                            detail: format!("missing byte token in vocab for piece `{sym}`"),
                        });
                    };
                    out.push(id);
                }
            }
        }
        Ok(())
    }

    fn encode_plain_segment(&self, text: &str, out: &mut Vec<u32>) -> LlmResult<()> {
        if text.is_empty() {
            return Ok(());
        }
        for chunk in pretokenize_qwen3(text) {
            self.encode_bpe_piece(chunk, out)?;
        }
        Ok(())
    }
}

/// Splits `text` using Qwen2/Qwen3 pre-tokenization rules, reproducing `\s+(?!\S)` without
/// regex lookahead.
fn pretokenize_qwen3(text: &str) -> Vec<&str> {
    let Some(re) = qwen3_pretokenize_regex() else {
        return vec![text];
    };
    let mut chunks = Vec::new();
    let mut cursor = 0;
    while cursor < text.len() {
        let Some(m) = re.find_at(text, cursor) else {
            chunks.push(&text[cursor..]);
            break;
        };
        if m.start() > cursor {
            chunks.push(&text[cursor..m.start()]);
        }
        let mut end = m.end();
        let slice = &text[m.start()..end];

        // Emulate `\s+(?!\S)`: if a pure horizontal-whitespace match has >= 2 chars and is
        // immediately followed by a non-whitespace char, leave the final whitespace char so the
        // next iteration attaches it to the following word or punctuation token.
        if end < text.len()
            && !slice.contains('\n')
            && !slice.contains('\r')
            && slice.chars().all(char::is_whitespace)
            && let Some(next_ch) = text[end..].chars().next()
            && !next_ch.is_whitespace()
            && let Some((last_idx, _)) = slice.char_indices().next_back()
            && last_idx > 0
        {
            end = m.start() + last_idx;
        }

        if end > m.start() {
            chunks.push(&text[m.start()..end]);
            cursor = end;
        } else {
            chunks.push(slice);
            cursor = m.end();
        }
    }
    chunks
}

impl Qwen3Tokenizer for Qwen3BpeTokenizer {
    fn tokenize(&self, text: &str, _add_bos: bool) -> LlmResult<Vec<u32>> {
        let mut out = Vec::new();
        if text.is_empty() {
            return Ok(out);
        }

        if self.special_tokens.is_empty() {
            self.encode_plain_segment(text, &mut out)?;
            return Ok(out);
        }

        let mut cursor = 0;
        while cursor < text.len() {
            let rest = &text[cursor..];
            // Find the earliest (and longest on tie) special token occurrence in `rest`.
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (lit, id) in &self.special_tokens {
                if let Some(pos) = rest.find(lit.as_str()) {
                    let cand = (pos, lit.len(), *id);
                    earliest = match earliest {
                        None => Some(cand),
                        Some(cur) => {
                            if cand.0 < cur.0 || (cand.0 == cur.0 && cand.1 > cur.1) {
                                Some(cand)
                            } else {
                                Some(cur)
                            }
                        }
                    };
                }
            }

            match earliest {
                Some((rel_pos, lit_len, id)) => {
                    if rel_pos > 0 {
                        self.encode_plain_segment(&rest[..rel_pos], &mut out)?;
                    }
                    out.push(id);
                    cursor += rel_pos + lit_len;
                }
                None => {
                    self.encode_plain_segment(rest, &mut out)?;
                    break;
                }
            }
        }
        Ok(out)
    }

    fn detokenize(&self, tokens: &[u32]) -> LlmResult<Zeroizing<String>> {
        let mut raw_bytes = Vec::with_capacity(tokens.len() * 4);
        for &tok in tokens {
            if self.eos_ids.contains(&tok) {
                continue;
            }
            if let Some(lit) = self.special_id_to_literal.get(&tok) {
                raw_bytes.extend_from_slice(lit.as_bytes());
                continue;
            }
            let idx = tok as usize;
            if idx >= self.vocab_size {
                return Err(LlmError::InferenceFailed {
                    context: "qwen3 bpe detokenize",
                    detail: format!("token id {tok} out of bounds for vocab {}", self.vocab_size),
                });
            }
            let Some(piece) = self.id_to_piece[idx].as_deref() else {
                return Err(LlmError::InferenceFailed {
                    context: "qwen3 bpe detokenize",
                    detail: format!("token id {tok} missing from tokenizer vocab"),
                });
            };
            for ch in piece.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    raw_bytes.push(b);
                } else {
                    let mut utf8 = [0_u8; 4];
                    raw_bytes.extend_from_slice(ch.encode_utf8(&mut utf8).as_bytes());
                }
            }
        }
        Ok(Zeroizing::new(
            String::from_utf8_lossy(&raw_bytes).into_owned(),
        ))
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_full_byte_vocab_json(extra_vocab: &[(&str, u32)], merges_json: &str) -> String {
        let (byte_to_char, _) = build_gpt2_byte_tables();
        let mut entries = Vec::new();
        for (byte_val, ch) in byte_to_char.iter().enumerate() {
            let key = serde_json::to_string(&ch.to_string()).unwrap_or_default();
            entries.push(format!("{key}: {byte_val}"));
        }
        for &(piece, id) in extra_vocab {
            let key = serde_json::to_string(piece).unwrap_or_default();
            entries.push(format!("{key}: {id}"));
        }
        format!(
            r#"{{
                "added_tokens": [
                    {{"id": 300, "content": "<|endoftext|>", "special": true}},
                    {{"id": 301, "content": "<|im_start|>", "special": true}},
                    {{"id": 302, "content": "<|im_end|>", "special": true}},
                    {{"id": 303, "content": "<think>", "special": true}},
                    {{"id": 304, "content": "</think>", "special": true}}
                ],
                "model": {{
                    "vocab": {{{vocab}}},
                    "merges": {merges_json}
                }}
            }}"#,
            vocab = entries.join(", ")
        )
    }

    #[test]
    fn gpt2_byte_table_is_exact_256_bijection() {
        let (b2c, c2b) = build_gpt2_byte_tables();
        assert_eq!(c2b.len(), 256);
        for b in 0_u8..=255 {
            let ch = b2c[b as usize];
            assert_eq!(c2b.get(&ch).copied(), Some(b));
        }
        // Space (0x20) maps to 'Ġ' (U+0120) in GPT-2 BPE.
        assert_eq!(b2c[b' ' as usize], 'Ġ');
        // Newline (0x0A) maps to 'Ċ' (U+010A) in GPT-2 BPE.
        assert_eq!(b2c[b'\n' as usize], 'Ċ');
    }

    #[test]
    fn encodes_bpe_merges_special_tokens_and_roundtrips_utf8() {
        let json = build_full_byte_vocab_json(
            &[
                ("he", 256),
                ("ll", 257),
                ("hell", 258),
                ("hello", 259),
                ("Ġw", 260),
                ("Ġwo", 261),
                ("Ġwor", 262),
                ("Ġworl", 263),
                ("Ġworld", 264),
            ],
            r#"["h e", "l l", "he ll", "hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d"]"#,
        );
        let tok_res = Qwen3BpeTokenizer::from_json_bytes(json.as_bytes(), 320);
        assert!(tok_res.is_ok(), "tokenizer load failed: {tok_res:?}");
        let Ok(tok) = tok_res else { return };

        assert_eq!(tok.eos_token_ids(), &[302, 300]);

        let prompt = "<|im_start|>user\nhello world café 🚀<|im_end|>";
        let ids_res = tok.tokenize(prompt, false);
        assert!(ids_res.is_ok());
        let Ok(ids) = ids_res else { return };

        // Atomic special token at start and end.
        assert_eq!(ids.first().copied(), Some(301));
        assert_eq!(ids.last().copied(), Some(302));
        // Merged words present as single IDs.
        assert!(
            ids.contains(&259),
            "expected merged `hello` (259) in {ids:?}"
        );
        assert!(
            ids.contains(&264),
            "expected merged ` world` (264) in {ids:?}"
        );

        let decoded_res = tok.detokenize(&ids);
        assert!(decoded_res.is_ok());
        let Ok(decoded) = decoded_res else { return };
        // EOS (`<|im_end|>`) is stripped on detokenize; `<|im_start|>` and UTF-8 emoji roundtrip.
        assert_eq!(decoded.as_str(), "<|im_start|>user\nhello world café 🚀");
    }

    #[test]
    fn supports_array_pair_merges_and_lookahead_whitespace_split() {
        let json = build_full_byte_vocab_json(
            &[("Ġw", 260), ("Ġworld", 261)],
            r#"[["Ġ", "w"], ["Ġw", "o"], ["Ġwo", "r"], ["Ġwor", "l"], ["Ġworl", "d"]]"#,
        );
        let tok = Qwen3BpeTokenizer::from_json_bytes(json.as_bytes(), 320);
        assert!(tok.is_ok());

        let chunks = pretokenize_qwen3("hello   world");
        assert_eq!(chunks, vec!["hello", "  ", " world"]);
    }

    #[test]
    fn rejects_out_of_bounds_token_id() {
        let json = build_full_byte_vocab_json(&[], "[]");
        let err = Qwen3BpeTokenizer::from_json_bytes(json.as_bytes(), 260);
        assert!(matches!(
            err,
            Err(MetalEngineError::TokenOutOfBounds { .. })
        ));
    }
}
