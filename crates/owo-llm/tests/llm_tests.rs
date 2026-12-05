//! Comprehensive TDD integration tests for `owo-llm`:
//! - Generic pure-Rust PLD lossless bit-exact equivalence vs vanilla `M = 1` greedy decoding
//!   and `>= 2.5x` step reduction on dictation cleanup transcripts
//! - `DeterministicCleanupBackend` filler/stutter/self-repair/ITN/sentinel cleanup, KV/RAM
//!   lifecycle, and end-to-end integration with `owo_dictation::DictationPipeline`
//! - Safe-Rust GGUF binary pre-validator adversarial/overflow/pickle/symlink/SHA-256 tests
//! - 3-state 16 GB Apple Silicon RAM lifecycle transitions, 16 KB `madvise` alignment,
//!   pressure escalation, `on_hotkey_down()` async reload, and live macOS pressure source smoke

use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use owo_core::{AppContext, PRIVATE_DIR_MODE, ToneProfile};
use owo_dictation::{
    DictationPipeline, ExecutionPath, FixedClock, PhoneticIndex, PipelineConfig, PreparedTurn,
    RandomSource, STATIC_SYSTEM_PROMPT, SnippetEngine,
};
use owo_llm::{
    APPLE_SILICON_PAGE_SIZE, CLEANED_CLOSE_TAG, CleanupBackend, CleanupRequest,
    DEFAULT_DEEP_SLEEP_IDLE_MS, DEFAULT_STANDBY_IDLE_MS, DeterministicCleanupBackend, GGUF_MAGIC,
    GgufLimits, LifecycleClock, LifecycleConfig, LlmError, LlmResult, MappedWeightRegion,
    MemoryAdviceHook, MemoryLifecycleCoordinator, MemoryPressureLevel, MemoryPressureMonitor,
    MetalPurgeableState, ModelManifestPin, PldConfig, RamState, ReloadDispatcher, TokenStepBackend,
    align_madvise_range, clean_transcript_deterministic, compute_max_tokens, decode_pressure_flags,
    decode_vanilla_greedy, decode_with_pld, find_pld_draft, format_qwen3_full_prompt,
    format_qwen3_system_prefix, format_qwen3_user_turn_and_prefill, reject_pickle_extension,
    validate_gguf_bytes, validate_gguf_file,
};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

/// Deterministic mock `TokenStepBackend` whose argmax next-token prediction depends strictly on
/// the exact sequence of tokens in the KV cache (`kv_tokens[0..=pos]`), matching a real
/// causal Transformer at `temperature = 0.0` (greedy decoding).
///
/// Specifically, given a target output sequence `target_tokens` emitted after `prompt_len`
/// prompt tokens:
/// - Whenever the generated prefix in KV matches `target_tokens[..gen_len]`, it predicts
///   `target_tokens[gen_len]` (or `EOS_ID` once exhausted).
/// - Whenever a speculative draft diverges from `target_tokens`, it predicts a deterministic
///   hash of the diverged prefix so any un-rolled-back KV corruption immediately breaks parity.
#[derive(Debug, Clone)]
struct DeterministicOracleBackend {
    vocab_to_id: HashMap<String, u32>,
    id_to_vocab: Vec<String>,
    eos_ids: Vec<u32>,
    prompt_len: usize,
    kv_tokens: Vec<u32>,
    target_tokens: Vec<u32>,
    eval_calls: usize,
    truncate_calls: usize,
}

const EOS_TOKEN_ID: u32 = 1;

impl DeterministicOracleBackend {
    fn from_corpus(words: &[&str], target_words: &[&str], prompt_len: usize) -> Self {
        let mut vocab_to_id = HashMap::new();
        let mut id_to_vocab = vec!["<bos>".to_owned(), "<eos>".to_owned()];
        vocab_to_id.insert("<bos>".to_owned(), 0);
        vocab_to_id.insert("<eos>".to_owned(), EOS_TOKEN_ID);

        for word in words.iter().chain(target_words.iter()) {
            if !vocab_to_id.contains_key(*word) {
                let id = u32::try_from(id_to_vocab.len()).unwrap_or(u32::MAX);
                vocab_to_id.insert((*word).to_owned(), id);
                id_to_vocab.push((*word).to_owned());
            }
        }

        let target_tokens = target_words
            .iter()
            .filter_map(|w| vocab_to_id.get(*w).copied())
            .collect();

        // Populate initial prompt slots in KV cache.
        let kv_tokens = vec![0_u32; prompt_len];

        Self {
            vocab_to_id,
            id_to_vocab,
            eos_ids: vec![EOS_TOKEN_ID],
            prompt_len,
            kv_tokens,
            target_tokens,
            eval_calls: 0,
            truncate_calls: 0,
        }
    }

    fn encode_words(&self, words: &[&str]) -> Vec<u32> {
        words
            .iter()
            .filter_map(|w| self.vocab_to_id.get(*w).copied())
            .collect()
    }

    fn first_token(&self) -> u32 {
        self.target_tokens.first().copied().unwrap_or(EOS_TOKEN_ID)
    }

    fn predict_after(&self, kv_prefix: &[u32]) -> u32 {
        if kv_prefix.len() < self.prompt_len {
            return EOS_TOKEN_ID;
        }
        let generated_so_far = &kv_prefix[self.prompt_len..];
        let matches_target = generated_so_far.len() <= self.target_tokens.len()
            && generated_so_far == &self.target_tokens[..generated_so_far.len()];
        if matches_target {
            self.target_tokens
                .get(generated_so_far.len())
                .copied()
                .unwrap_or(EOS_TOKEN_ID)
        } else {
            // Deterministic off-path prediction to detect any missed KV truncation.
            let mix = generated_so_far
                .iter()
                .fold(17_u32, |acc, &t| acc.wrapping_mul(31).wrapping_add(t));
            let vocab_len = u32::try_from(self.id_to_vocab.len()).unwrap_or(2);
            2 + (mix % vocab_len.saturating_sub(2).max(1))
        }
    }
}

impl TokenStepBackend for DeterministicOracleBackend {
    fn tokenize(&self, text: &str, _add_bos: bool) -> LlmResult<Vec<u32>> {
        let mut out = Vec::new();
        for piece in text.split_whitespace() {
            if let Some(&id) = self.vocab_to_id.get(piece) {
                out.push(id);
            }
        }
        Ok(out)
    }

    fn detokenize(&self, tokens: &[u32]) -> LlmResult<Zeroizing<String>> {
        let mut out = String::new();
        for (idx, &tok) in tokens.iter().enumerate() {
            if idx > 0 {
                out.push(' ');
            }
            if let Some(piece) = self.id_to_vocab.get(tok as usize) {
                out.push_str(piece);
            }
        }
        Ok(Zeroizing::new(out))
    }

    fn eval_batch_argmax(&mut self, tokens: &[u32], start_pos: usize) -> LlmResult<Vec<u32>> {
        if start_pos != self.kv_tokens.len() {
            return Err(LlmError::KvCacheOutOfBounds {
                requested: start_pos,
                current_pos: self.kv_tokens.len(),
            });
        }
        self.eval_calls += 1;
        let mut predictions = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            self.kv_tokens.push(tok);
            predictions.push(self.predict_after(&self.kv_tokens));
        }
        Ok(predictions)
    }

    fn truncate_kv(&mut self, keep_tokens: usize) -> LlmResult<()> {
        if keep_tokens > self.kv_tokens.len() {
            return Err(LlmError::KvCacheOutOfBounds {
                requested: keep_tokens,
                current_pos: self.kv_tokens.len(),
            });
        }
        self.truncate_calls += 1;
        self.kv_tokens.truncate(keep_tokens);
        Ok(())
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }
}

#[derive(Debug)]
struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(label: &str) -> LlmResult<Self> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("owo-llm-{label}-{pid}-{seq}"));
        fs::create_dir_all(&path).map_err(|source| LlmError::Io {
            context: "create test temp dir",
            source,
        })?;
        fs::set_permissions(&path, fs::Permissions::from_mode(PRIVATE_DIR_MODE)).map_err(
            |source| LlmError::Io {
                context: "chmod 0700 test temp dir",
                source,
            },
        )?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!("owo-llm test: failed to remove {}: {err}", self.0.display());
        }
    }
}

/// Builds a minimal valid synthetic GGUF v3 binary in memory for validator tests.
fn build_synthetic_gguf(
    alignment: Option<u32>,
    include_chat_template: bool,
    tensor_dims: &[u64],
    tensor_offset: u64,
    payload_bytes: usize,
) -> Vec<u8> {
    let mut buf = Vec::new();
    // Header: magic, version=3, tensor_count=1, metadata_kv_count
    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&3_u32.to_le_bytes());
    buf.extend_from_slice(&1_u64.to_le_bytes());

    let mut kv_count: u64 = 1; // general.architecture
    if alignment.is_some() {
        kv_count += 1;
    }
    if include_chat_template {
        kv_count += 1;
    }
    buf.extend_from_slice(&kv_count.to_le_bytes());

    // KV 1: general.architecture = "qwen3" (type 8 = STRING)
    push_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8_u32.to_le_bytes());
    push_gguf_str(&mut buf, "qwen3");

    if let Some(align) = alignment {
        // general.alignment (type 4 = UINT32)
        push_gguf_str(&mut buf, "general.alignment");
        buf.extend_from_slice(&4_u32.to_le_bytes());
        buf.extend_from_slice(&align.to_le_bytes());
    }

    if include_chat_template {
        // Malicious-looking Jinja template MUST be ignored safely, never evaluated.
        push_gguf_str(&mut buf, "tokenizer.chat_template");
        buf.extend_from_slice(&8_u32.to_le_bytes());
        push_gguf_str(&mut buf, "{{ cycler.__init__.__globals__.os.popen('id') }}");
    }

    // Tensor 0: "blk.0.attn_q.weight", ggml_type = 0 (F32, 4 bytes/elem)
    push_gguf_str(&mut buf, "blk.0.attn_q.weight");
    buf.extend_from_slice(&(tensor_dims.len() as u32).to_le_bytes());
    for &d in tensor_dims {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    buf.extend_from_slice(&0_u32.to_le_bytes()); // GGML_TYPE_F32
    buf.extend_from_slice(&tensor_offset.to_le_bytes());

    let align = usize::try_from(alignment.unwrap_or(32)).unwrap_or(32);
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
    buf.resize(buf.len() + payload_bytes, 0xAB);
    buf
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

// ============================================================================
// 1. Backend helpers & static Qwen3 /no_think template tests
// ============================================================================

#[test]
fn compute_max_tokens_matches_formula_and_checks_overflow() -> LlmResult<()> {
    assert_eq!(compute_max_tokens(0)?, 16);
    assert_eq!(compute_max_tokens(1)?, 18); // ceil(1.35) + 16 = 2 + 16
    assert_eq!(compute_max_tokens(100)?, 151); // 135 + 16
    assert_eq!(compute_max_tokens(101)?, 153); // ceil(136.35) + 16 = 137 + 16
    assert!(matches!(
        compute_max_tokens(usize::MAX),
        Err(LlmError::ArithmeticOverflow { .. })
    ));
    Ok(())
}

#[test]
fn static_qwen3_no_think_template_format_and_redaction() {
    let prefix = format_qwen3_system_prefix(STATIC_SYSTEM_PROMPT);
    assert!(prefix.starts_with("<|im_start|>system\n"));
    assert!(prefix.ends_with("<|im_end|>\n"));
    assert!(prefix.contains(STATIC_SYSTEM_PROMPT));

    let suffix = format_qwen3_user_turn_and_prefill("USER_BODY", "<cleaned>");
    assert_eq!(
        suffix.as_str(),
        "<|im_start|>user\nUSER_BODY<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n<cleaned>"
    );

    let full = format_qwen3_full_prompt("SYS", "USR", "<cleaned>");
    assert_eq!(
        full.as_str(),
        "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nUSR<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n<cleaned>"
    );

    let req = CleanupRequest::new("top-secret-user-turn", "top-secret-asr");
    let dbg = format!("{req:?}");
    assert!(!dbg.contains("top-secret-user-turn"));
    assert!(!dbg.contains("top-secret-asr"));
    assert!(dbg.contains("[REDACTED]"));
}

// ============================================================================
// 2. Prompt Lookup Decoding (PLD) lossless equivalence & >= 2.5x speedup tests
// ============================================================================

#[test]
fn pld_bit_exact_equivalence_across_all_edge_cases() -> LlmResult<()> {
    struct Case<'a> {
        name: &'a str,
        haystack: Vec<&'a str>,
        target: Vec<&'a str>,
        max_tokens: usize,
    }

    let cases = vec![
        Case {
            name: "verbatim_copy",
            haystack: vec![
                "We",
                "need",
                "to",
                "deploy",
                "the",
                "new",
                "release",
                "before",
                "Friday",
                "afternoon",
                "so",
                "everyone",
                "can",
                "verify",
                "metrics",
                ".",
            ],
            target: vec![
                "We",
                "need",
                "to",
                "deploy",
                "the",
                "new",
                "release",
                "before",
                "Friday",
                "afternoon",
                "so",
                "everyone",
                "can",
                "verify",
                "metrics",
                ".",
                "</cleaned>",
            ],
            max_tokens: 64,
        },
        Case {
            name: "filler_deletions",
            haystack: vec![
                "um",
                "so",
                "basically",
                "we",
                "should",
                "uh",
                "refactor",
                "the",
                "cache",
                "layer",
                "er",
                "before",
                "merging",
                "the",
                "branch",
                "tomorrow",
                "morning",
            ],
            target: vec![
                "We",
                "should",
                "refactor",
                "the",
                "cache",
                "layer",
                "before",
                "merging",
                "the",
                "branch",
                "tomorrow",
                "morning",
                ".",
                "</cleaned>",
            ],
            max_tokens: 64,
        },
        Case {
            name: "mid_sentence_self_repair",
            haystack: vec![
                "Please", "schedule", "the", "sync", "for", "Tuesday", "no", "wait", "Thursday",
                "at", "three", "pm", "with", "the", "infra", "team",
            ],
            target: vec![
                "Please",
                "schedule",
                "the",
                "sync",
                "for",
                "Thursday",
                "at",
                "3pm",
                "with",
                "the",
                "infra",
                "team",
                ".",
                "</cleaned>",
            ],
            max_tokens: 64,
        },
        Case {
            name: "repeated_ngrams",
            haystack: vec![
                "the", "plan", "is", "simple", "the", "plan", "is", "fast", "the", "plan", "is",
                "local", "and", "the", "plan", "is", "private",
            ],
            target: vec![
                "the",
                "plan",
                "is",
                "simple",
                "the",
                "plan",
                "is",
                "fast",
                "the",
                "plan",
                "is",
                "local",
                "and",
                "the",
                "plan",
                "is",
                "private",
                "</cleaned>",
            ],
            max_tokens: 64,
        },
        Case {
            name: "stop_sequence_mid_draft",
            haystack: vec![
                "ship",
                "the",
                "crate",
                "now",
                "</cleaned>",
                "extra",
                "trailing",
                "noise",
                "after",
                "stop",
            ],
            target: vec![
                "ship",
                "the",
                "crate",
                "now",
                "</cleaned>",
                "extra",
                "trailing",
                "noise",
            ],
            max_tokens: 64,
        },
        Case {
            name: "eos_mid_draft",
            haystack: vec![
                "keep", "it", "short", "and", "sweet", "never", "emitted", "tail", "tokens",
            ],
            target: vec!["keep", "it", "short", "and", "sweet"],
            max_tokens: 64,
        },
        Case {
            name: "max_tokens_cutoff",
            haystack: vec![
                "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve",
            ],
            target: vec![
                "one",
                "two",
                "three",
                "four",
                "five",
                "six",
                "seven",
                "eight",
                "nine",
                "ten",
                "eleven",
                "twelve",
                "</cleaned>",
            ],
            max_tokens: 7,
        },
        Case {
            name: "empty_haystack",
            haystack: vec![],
            target: vec!["Hello", "world", ".", "</cleaned>"],
            max_tokens: 16,
        },
        Case {
            name: "zero_max_tokens",
            haystack: vec!["one", "two", "three"],
            target: vec!["one", "two", "three"],
            max_tokens: 0,
        },
        Case {
            name: "immediate_eos_on_first_token",
            haystack: vec!["alpha", "beta", "gamma"],
            target: vec![],
            max_tokens: 16,
        },
    ];

    let config = PldConfig::default();
    for case in &cases {
        let mut pld_backend =
            DeterministicOracleBackend::from_corpus(&case.haystack, &case.target, 16);
        let mut vanilla_backend = pld_backend.clone();
        let haystack_ids = pld_backend.encode_words(&case.haystack);
        let first_tok = pld_backend.first_token();

        let pld_out = decode_with_pld(
            &mut pld_backend,
            16,
            first_tok,
            &haystack_ids,
            case.max_tokens,
            &config,
        )?;
        let vanilla_out = decode_vanilla_greedy(
            &mut vanilla_backend,
            16,
            first_tok,
            case.max_tokens,
            &config.stop_sequences,
        )?;

        assert_eq!(
            pld_out.tokens, vanilla_out.tokens,
            "PLD token mismatch on case `{}`",
            case.name
        );
        assert_eq!(
            pld_out.text.as_str(),
            vanilla_out.text.as_str(),
            "PLD text mismatch on case `{}`",
            case.name
        );
        assert!(
            pld_out.tokens.len() <= case.max_tokens,
            "PLD exceeded max_tokens on case `{}`",
            case.name
        );
    }
    Ok(())
}

#[test]
fn pld_achieves_at_least_2_5x_step_reduction_on_dictation_transcript() -> LlmResult<()> {
    let raw_asr = vec![
        "um",
        "so",
        "when",
        "we",
        "ship",
        "the",
        "new",
        "local",
        "cleanup",
        "engine",
        "we",
        "want",
        "zero",
        "network",
        "dependencies",
        "in",
        "every",
        "core",
        "crate",
        "and",
        "uh",
        "we",
        "also",
        "want",
        "deterministic",
        "greedy",
        "decoding",
        "with",
        "prompt",
        "lookup",
        "speculation",
        "so",
        "that",
        "sixty",
        "word",
        "dictations",
        "finish",
        "in",
        "under",
        "two",
        "hundred",
        "milliseconds",
        "on",
        "sixteen",
        "gigabyte",
        "apple",
        "silicon",
        "macs",
        "er",
        "while",
        "keeping",
        "memory",
        "usage",
        "strictly",
        "bounded",
        "alongside",
        "chrome",
        "and",
        "the",
        "editor",
        "without",
        "triggering",
        "swap",
        "pressure",
    ];
    let cleaned = vec![
        "So",
        "when",
        "we",
        "ship",
        "the",
        "new",
        "local",
        "cleanup",
        "engine",
        "we",
        "want",
        "zero",
        "network",
        "dependencies",
        "in",
        "every",
        "core",
        "crate",
        "and",
        "we",
        "also",
        "want",
        "deterministic",
        "greedy",
        "decoding",
        "with",
        "prompt",
        "lookup",
        "speculation",
        "so",
        "that",
        "sixty",
        "word",
        "dictations",
        "finish",
        "in",
        "under",
        "two",
        "hundred",
        "milliseconds",
        "on",
        "sixteen",
        "gigabyte",
        "apple",
        "silicon",
        "macs",
        "while",
        "keeping",
        "memory",
        "usage",
        "strictly",
        "bounded",
        "alongside",
        "chrome",
        "and",
        "the",
        "editor",
        "without",
        "triggering",
        "swap",
        "pressure",
        ".",
        CLEANED_CLOSE_TAG,
    ];

    let mut pld_backend = DeterministicOracleBackend::from_corpus(&raw_asr, &cleaned, 32);
    let mut vanilla_backend = pld_backend.clone();
    let haystack_ids = pld_backend.encode_words(&raw_asr);
    let first_tok = pld_backend.first_token();
    let max_tokens = compute_max_tokens(raw_asr.len())?;

    let pld_out = decode_with_pld(
        &mut pld_backend,
        32,
        first_tok,
        &haystack_ids,
        max_tokens,
        &PldConfig::default(),
    )?;
    let vanilla_out = decode_vanilla_greedy(
        &mut vanilla_backend,
        32,
        first_tok,
        max_tokens,
        &[CLEANED_CLOSE_TAG.to_owned()],
    )?;

    assert_eq!(pld_out.tokens, vanilla_out.tokens);
    assert_eq!(pld_out.text.as_str(), vanilla_out.text.as_str());
    let speedup = vanilla_out.forward_steps as f64 / pld_out.forward_steps as f64;
    assert!(
        speedup >= 2.5,
        "expected >= 2.5x forward-step reduction, got {speedup:.2}x (vanilla={}, pld={})",
        vanilla_out.forward_steps,
        pld_out.forward_steps
    );
    assert!(pld_out.pld_accept_rate > 0.70);
    Ok(())
}

#[test]
fn pld_draft_lookup_falls_back_from_trigram_to_bigram() {
    let haystack = [10, 20, 30, 40, 50, 60, 70];
    // Trigram [20, 30, 40] matches -> proposes [50, 60, 70].
    assert_eq!(
        find_pld_draft(&haystack, &[20, 30, 40], 3, 2, 12),
        &[50, 60, 70]
    );
    // Trigram [99, 30, 40] misses, bigram [30, 40] hits -> proposes [50, 60, 70].
    assert_eq!(
        find_pld_draft(&haystack, &[99, 30, 40], 3, 2, 12),
        &[50, 60, 70]
    );
    // Respects draft_k cap.
    assert_eq!(find_pld_draft(&haystack, &[20, 30, 40], 3, 2, 2), &[50, 60]);
    // Empty draft when fewer than min_ngram generated tokens.
    assert!(find_pld_draft(&haystack, &[30], 3, 2, 12).is_empty());
}

// ============================================================================
// 3. DeterministicCleanupBackend & owo-dictation integration tests
// ============================================================================

#[test]
fn deterministic_cleanup_handles_fillers_semantic_like_stutters_repairs_itn_and_sentinels() {
    assert_eq!(
        clean_transcript_deterministic("um I uh really like this new build").as_str(),
        "I really like this new build."
    );
    assert_eq!(
        clean_transcript_deterministic("it looks like a solid release").as_str(),
        "It looks like a solid release."
    );
    assert_eq!(
        clean_transcript_deterministic("we we should um ship the the fix now").as_str(),
        "We should ship the fix now."
    );
    assert_eq!(
        clean_transcript_deterministic("lets meet tuesday no wait wednesday at three pm").as_str(),
        "Let's meet wednesday at 3 pm."
    );
    assert_eq!(
        clean_transcript_deterministic("send it to bob wait no alice").as_str(),
        "Send it to alice."
    );
    assert_eq!(
        clean_transcript_deterministic(
            "book the room for five minutes actually make it ten minutes"
        )
        .as_str(),
        "Book the room for 10 minutes."
    );
    assert_eq!(
        clean_transcript_deterministic("email me at «SNIP_0» please").as_str(),
        "Email me at «SNIP_0» please."
    );
    assert_eq!(
        clean_transcript_deterministic("what is the status of the release").as_str(),
        "What is the status of the release?"
    );
    assert_eq!(
        clean_transcript_deterministic("deploy to staging scratch that ship to production")
            .as_str(),
        "Ship to production."
    );
}

#[test]
fn deterministic_cleanup_keeps_spoken_number_compounds_whole() {
    // Issue #127: half of a spoken compound is never rewritten on its own.
    assert_eq!(
        clean_transcript_deterministic("lets meet at four thirty").as_str(),
        "Let's meet at four thirty."
    );
    assert_eq!(
        clean_transcript_deterministic("it went from eight fifty to six fifty").as_str(),
        "It went from eight fifty to six fifty."
    );
    assert_eq!(
        clean_transcript_deterministic("it costs four twenty dollars").as_str(),
        "It costs four twenty dollars."
    );
    assert_eq!(
        clean_transcript_deterministic("lets meet at three").as_str(),
        "Let's meet at 3."
    );
    // Issue #127: repeated number words are digits, not stutters.
    assert_eq!(
        clean_transcript_deterministic("due april fifteenth twenty twenty six").as_str(),
        "Due april fifteenth twenty twenty six."
    );
    assert_eq!(
        clean_transcript_deterministic("call five five five zero one nine nine").as_str(),
        "Call five five five zero one nine nine."
    );
    assert_eq!(
        clean_transcript_deterministic("before twenty six dash zero six dash zero one").as_str(),
        "Before twenty six dash zero six dash zero one."
    );
    assert_eq!(
        clean_transcript_deterministic("call five five five oh oh one two").as_str(),
        "Call five five five oh oh one two."
    );
    assert_eq!(
        clean_transcript_deterministic("pin is 1 2 1 2").as_str(),
        "Pin is 1 2 1 2."
    );
    assert_eq!(
        clean_transcript_deterministic("meet at three. one more thing").as_str(),
        "Meet at 3. one more thing."
    );
}

#[test]
fn config_validators_reject_out_of_range_bounds_on_both_sides() {
    let pld_low = PldConfig {
        draft_k: 7,
        ..Default::default()
    };
    assert!(matches!(
        pld_low.validate(),
        Err(LlmError::InvalidConfig {
            field: "draft_k",
            ..
        })
    ));
    let pld_high = PldConfig {
        draft_k: 17,
        ..Default::default()
    };
    assert!(matches!(
        pld_high.validate(),
        Err(LlmError::InvalidConfig {
            field: "draft_k",
            ..
        })
    ));
    let pld_ngram = PldConfig {
        min_ngram: 4,
        max_ngram: 3,
        ..Default::default()
    };
    assert!(matches!(
        pld_ngram.validate(),
        Err(LlmError::InvalidConfig {
            field: "min_ngram",
            ..
        })
    ));

    let bad_lc = LifecycleConfig {
        standby_after_ms: 300_000,
        deep_sleep_after_ms: 300_000,
    };
    assert!(matches!(
        bad_lc.validate(),
        Err(LlmError::InvalidConfig {
            field: "lifecycle_thresholds",
            ..
        })
    ));
}

#[test]
fn deterministic_backend_honors_kv_prefix_zero_kv_and_ram_state_transitions() -> LlmResult<()> {
    let mut backend = DeterministicCleanupBackend::new();
    assert_eq!(backend.ram_state(), RamState::Active);

    let handle = backend.warm_static_prefix(STATIC_SYSTEM_PROMPT)?;
    assert!(handle.token_len > 0);
    assert!(backend.has_warm_prefix());
    assert_eq!(backend.kv_position(), handle.token_len);

    let req = CleanupRequest::new("um test user turn", "um we should ship the patch");
    let resp = backend.rewrite_with_pld(&req)?;
    assert_eq!(resp.text.as_str(), "We should ship the patch.");
    // Post-turn KV must be rolled back / wiped cleanly so prior turn never lingers.
    assert!(backend.kv_position() <= handle.token_len);

    backend.zero_kv_cache()?;
    assert_eq!(backend.kv_position(), 0);
    assert!(!backend.has_warm_prefix());

    backend.enter_standby()?;
    assert_eq!(backend.ram_state(), RamState::Standby);

    backend.enter_deep_sleep()?;
    assert_eq!(backend.ram_state(), RamState::DeepSleep);

    backend.ensure_active()?;
    assert_eq!(backend.ram_state(), RamState::Active);

    assert!(matches!(
        backend.truncate_kv(999_999),
        Err(LlmError::KvCacheOutOfBounds { .. })
    ));
    Ok(())
}

struct FixedRandom([u8; 4]);

impl RandomSource for FixedRandom {
    fn fill_bytes(&self, dest: &mut [u8]) -> owo_dictation::DictationResult<()> {
        for (i, slot) in dest.iter_mut().enumerate() {
            *slot = self.0[i % self.0.len()];
        }
        Ok(())
    }
}

#[test]
fn deterministic_backend_integrates_end_to_end_with_owo_dictation_pipeline() -> LlmResult<()> {
    let pipeline = DictationPipeline::with_seams(
        SnippetEngine::compile(Vec::new())?,
        PhoneticIndex::build(Vec::new())?,
        Arc::new(FixedClock {
            year: 2026,
            month: 12,
            day: 3,
        }),
        Arc::new(FixedRandom([0x12, 0x34, 0x56, 0x78])),
        PipelineConfig::default(),
    );

    let ctx = AppContext::new(
        "com.tinyspeck.slackmacgap",
        "Slack",
        ToneProfile::default(),
        None,
        None,
        false,
    )?;

    let raw = "um lets meet tuesday no wait wednesday at three pm to review the rollout";
    let prepared = pipeline.prepare_turn(raw, &ctx)?;
    let turn = match &prepared {
        PreparedTurn::NeedsLlm(turn) => turn,
        PreparedTurn::Bypassed(_) => {
            return Err(LlmError::InferenceFailed {
                context: "test setup",
                detail: "expected NeedsLlm for filler + self-repair utterance".to_owned(),
            });
        }
    };

    let mut backend = DeterministicCleanupBackend::new();
    let _prefix = backend.warm_static_prefix(turn.prompt.system_prompt)?;
    let request = CleanupRequest::from_prompt_bundle(&turn.prompt);
    let response = backend.rewrite_with_pld(&request)?;
    backend.zero_kv_cache()?;

    let finalized = pipeline.finalize_turn(prepared, response.text.as_str())?;
    assert_eq!(finalized.path, ExecutionPath::LlmAccepted);
    assert!(finalized.violations.is_empty());
    assert!(finalized.text.expose().to_lowercase().contains("wednesday"));
    assert!(!finalized.text.expose().to_lowercase().contains("tuesday"));
    Ok(())
}

#[test]
fn deterministic_cleanup_strips_soft_fillers_collapses_phonetic_stutters_and_applies_phonetic_rag()
-> LlmResult<()> {
    use owo_dictation::{PhoneticCategory, PhoneticEntry, RetrievedCandidate};

    // Soft discourse fillers stripped while preserving semantic "actually" and repair cues.
    assert_eq!(
        clean_transcript_deterministic(
            "so um I think we should like basically ship the uh the fix today you know"
        )
        .as_str(),
        "So I think we should ship the fix today."
    );
    assert_eq!(
        clean_transcript_deterministic("I mean honestly it is literally broken").as_str(),
        "It is broken."
    );
    assert_eq!(
        clean_transcript_deterministic("actually, we should ship this now").as_str(),
        "We should ship this now."
    );
    assert_eq!(
        clean_transcript_deterministic("actually we should keep the prefix enabled").as_str(),
        "Actually we should keep the prefix enabled."
    );
    assert_eq!(
        clean_transcript_deterministic("I actually liked the dark pill design").as_str(),
        "I actually liked the dark pill design."
    );

    // Pure-filler utterance yields empty string (never resurrected into "Like.").
    assert_eq!(clean_transcript_deterministic("like").as_str(), "");
    assert_eq!(
        clean_transcript_deterministic("um uh like basically").as_str(),
        ""
    );

    // Adjacent phonetic/homophone stutters collapse cleanly while ordinary distinct words stay intact.
    assert_eq!(
        clean_transcript_deterministic("using WISPR whisper daily").as_str(),
        "Using whisper daily."
    );
    assert_eq!(
        clean_transcript_deterministic("WISPR whisper").as_str(),
        "Whisper."
    );
    assert_eq!(
        clean_transcript_deterministic("put it in an archive and test toast notifications")
            .as_str(),
        "Put it in an archive and test toast notifications."
    );

    // High-confidence (>= 0.85) PhoneticRAG alias substitution runs through DeterministicCleanupBackend,
    // while low-confidence (< 0.85) candidates are NOT substituted.
    let phonetic = PhoneticIndex::build(vec![PhoneticEntry {
        canonical: "OwO Speak".to_owned(),
        aliases: vec!["oh woe speak".to_owned()],
        category: PhoneticCategory::PersonalVocab,
        boost_weight: 0.8,
        case_sensitive: true,
    }])?;
    let pipeline = DictationPipeline::with_seams(
        SnippetEngine::compile(Vec::new())?,
        phonetic,
        Arc::new(FixedClock {
            year: 2026,
            month: 12,
            day: 4,
        }),
        Arc::new(FixedRandom([0x21, 0x43, 0x65, 0x87])),
        PipelineConfig::default(),
    );
    let ctx = AppContext::new(
        "com.tinyspeck.slackmacgap",
        "Slack",
        ToneProfile::default(),
        None,
        None,
        false,
    )?;

    let prepared = pipeline.prepare_turn("um try oh woe speak for dictation", &ctx)?;
    let turn = match &prepared {
        PreparedTurn::NeedsLlm(t) => t,
        PreparedTurn::Bypassed(_) => {
            return Err(LlmError::InferenceFailed {
                context: "phonetic rag test",
                detail: "expected NeedsLlm".to_owned(),
            });
        }
    };
    let mut backend = DeterministicCleanupBackend::new();
    let request = CleanupRequest::from_prompt_bundle(&turn.prompt);
    let response = backend.rewrite_with_pld(&request)?;
    assert_eq!(response.text.as_str(), "Try OwO Speak for dictation.");

    let finalized = pipeline.finalize_turn(prepared, response.text.as_str())?;
    assert_eq!(finalized.path, ExecutionPath::LlmAccepted);
    // Slack (`AppProfile::Chat`) strips trailing period on short chat messages.
    assert_eq!(finalized.expose_text(), "Try OwO Speak for dictation");

    // Candidates below 0.85 must NOT substitute deterministically.
    let low_conf_req = CleanupRequest::new("user", "check the kernel logs")
        .with_phonetic_candidates(vec![RetrievedCandidate {
            canonical: "Colonel".to_owned(),
            category: PhoneticCategory::PersonalVocab,
            score: 0.84,
            matched_ngram: "kernel".to_owned(),
            case_sensitive: true,
        }]);
    let low_conf_resp = backend.rewrite_with_pld(&low_conf_req)?;
    assert_eq!(low_conf_resp.text.as_str(), "Check the kernel logs.");

    Ok(())
}

// ============================================================================
// 4. Safe-Rust GGUF Pre-Validator security tests
// ============================================================================

#[test]
fn gguf_validator_bans_all_pickle_extensions_case_insensitively() {
    for ext in ["pt", "pth", "bin", "ckpt", "PT", "CkPt"] {
        let path = PathBuf::from(format!("model.{ext}"));
        assert!(
            matches!(
                reject_pickle_extension(&path),
                Err(LlmError::PickleFormatBanned { .. })
            ),
            "expected pickle ban for .{ext}"
        );
    }
    assert!(reject_pickle_extension(Path::new("qwen3-0.6b-q4_k_m.gguf")).is_ok());
}

#[test]
fn gguf_validator_accepts_valid_gguf_and_ignores_malicious_jinja_template() -> LlmResult<()> {
    let bytes = build_synthetic_gguf(Some(64), true, &[16, 4], 0, 256);
    let validated = validate_gguf_bytes(&bytes, &GgufLimits::default())?;
    assert_eq!(validated.version, 3);
    assert_eq!(validated.tensor_count, 1);
    assert_eq!(validated.metadata_kv_count, 3);
    assert_eq!(validated.alignment, 64);
    assert_eq!(validated.file_len, bytes.len() as u64);
    Ok(())
}

#[test]
fn gguf_validator_rejects_malformed_headers_overflows_and_oob_tensors() {
    let limits = GgufLimits::default();

    // 1. Bad magic
    let mut bad_magic = build_synthetic_gguf(None, false, &[4], 0, 64);
    bad_magic[0] = b'X';
    assert!(matches!(
        validate_gguf_bytes(&bad_magic, &limits),
        Err(LlmError::InvalidGgufMagic { .. })
    ));

    // 2. Unsupported version (v1 and v99)
    let mut bad_ver = build_synthetic_gguf(None, false, &[4], 0, 64);
    bad_ver[4..8].copy_from_slice(&1_u32.to_le_bytes());
    assert!(matches!(
        validate_gguf_bytes(&bad_ver, &limits),
        Err(LlmError::UnsupportedGgufVersion { found: 1 })
    ));
    bad_ver[4..8].copy_from_slice(&99_u32.to_le_bytes());
    assert!(matches!(
        validate_gguf_bytes(&bad_ver, &limits),
        Err(LlmError::UnsupportedGgufVersion { found: 99 })
    ));

    // 3. Oversized tensor_count (OOM bomb)
    let mut huge_tensors = build_synthetic_gguf(None, false, &[4], 0, 64);
    huge_tensors[8..16].copy_from_slice(&(limits.max_tensor_count + 1).to_le_bytes());
    assert!(matches!(
        validate_gguf_bytes(&huge_tensors, &limits),
        Err(LlmError::GgufLimitExceeded {
            field: "tensor_count",
            ..
        })
    ));

    // 4. Oversized metadata_kv_count
    let mut huge_kv = build_synthetic_gguf(None, false, &[4], 0, 64);
    huge_kv[16..24].copy_from_slice(&(limits.max_metadata_kv_count + 1).to_le_bytes());
    assert!(matches!(
        validate_gguf_bytes(&huge_kv, &limits),
        Err(LlmError::GgufLimitExceeded {
            field: "metadata_kv_count",
            ..
        })
    ));

    // 5. Oversized string length in metadata key
    let mut huge_str = Vec::new();
    huge_str.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    huge_str.extend_from_slice(&3_u32.to_le_bytes());
    huge_str.extend_from_slice(&0_u64.to_le_bytes());
    huge_str.extend_from_slice(&1_u64.to_le_bytes());
    huge_str.extend_from_slice(&(limits.max_string_bytes + 1).to_le_bytes());
    assert!(matches!(
        validate_gguf_bytes(&huge_str, &limits),
        Err(LlmError::GgufLimitExceeded {
            field: "string_len",
            ..
        })
    ));

    // 6. Integer overflow in data_offset + tensor_offset
    let overflow_offset = build_synthetic_gguf(None, false, &[4], u64::MAX - 8, 64);
    assert!(matches!(
        validate_gguf_bytes(&overflow_offset, &limits),
        Err(LlmError::ArithmeticOverflow { .. })
    ));

    // 7. Tensor dim product overflow
    let overflow_dims = build_synthetic_gguf(None, false, &[u64::MAX / 2, 4], 0, 64);
    assert!(matches!(
        validate_gguf_bytes(&overflow_dims, &limits),
        Err(LlmError::ArithmeticOverflow { .. })
    ));

    // 8. Out-of-bounds tensor span (claims 1024 bytes of F32, only 64 bytes present)
    let oob = build_synthetic_gguf(None, false, &[256], 0, 64);
    assert!(matches!(
        validate_gguf_bytes(&oob, &limits),
        Err(LlmError::GgufTensorOutOfBounds { .. })
    ));

    // 9. Truncated header
    assert!(matches!(
        validate_gguf_bytes(&[0x47, 0x47, 0x55], &limits),
        Err(LlmError::GgufUnexpectedEof { .. })
    ));

    // 10. Crafted tiny file claiming max_string_bytes fails before heap allocation with EOF
    let mut bomb_str = Vec::new();
    bomb_str.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    bomb_str.extend_from_slice(&3_u32.to_le_bytes());
    bomb_str.extend_from_slice(&0_u64.to_le_bytes());
    bomb_str.extend_from_slice(&1_u64.to_le_bytes());
    bomb_str.extend_from_slice(&limits.max_string_bytes.to_le_bytes());
    assert!(matches!(
        validate_gguf_bytes(&bomb_str, &limits),
        Err(LlmError::GgufUnexpectedEof { .. })
    ));
}

#[test]
fn gguf_file_validator_enforces_root_jail_symlink_rejection_and_sha256_pin() -> LlmResult<()> {
    let root = TempDirGuard::new("gguf-root")?;
    let outside = TempDirGuard::new("gguf-outside")?;

    let valid_bytes = build_synthetic_gguf(Some(32), false, &[8], 0, 64);
    let model_path = root.path().join("qwen3-0.6b.gguf");
    fs::write(&model_path, &valid_bytes).map_err(|source| LlmError::Io {
        context: "write valid gguf",
        source,
    })?;

    // Valid with matching pin
    let pin = ModelManifestPin {
        expected_bytes: valid_bytes.len() as u64,
        expected_sha256_hex: sha256_hex(&valid_bytes),
    };
    let validated = validate_gguf_file(
        root.path(),
        Path::new("qwen3-0.6b.gguf"),
        &GgufLimits::default(),
        Some(&pin),
    )?;
    assert_eq!(
        validated.sha256_hex.as_deref(),
        Some(pin.expected_sha256_hex.as_str())
    );

    // SHA-256 mismatch
    let bad_hash_pin = ModelManifestPin {
        expected_bytes: valid_bytes.len() as u64,
        expected_sha256_hex: "0".repeat(64),
    };
    assert!(matches!(
        validate_gguf_file(
            root.path(),
            Path::new("qwen3-0.6b.gguf"),
            &GgufLimits::default(),
            Some(&bad_hash_pin),
        ),
        Err(LlmError::ModelSha256Mismatch { .. })
    ));

    // Byte-size mismatch
    let bad_size_pin = ModelManifestPin {
        expected_bytes: (valid_bytes.len() as u64) + 1,
        expected_sha256_hex: sha256_hex(&valid_bytes),
    };
    assert!(matches!(
        validate_gguf_file(
            root.path(),
            Path::new("qwen3-0.6b.gguf"),
            &GgufLimits::default(),
            Some(&bad_size_pin),
        ),
        Err(LlmError::ModelSizeMismatch { .. })
    ));

    // Path traversal rejected
    assert!(
        validate_gguf_file(
            root.path(),
            Path::new("../escape.gguf"),
            &GgufLimits::default(),
            None,
        )
        .is_err()
    );

    // Symlink escaping root rejected
    let outside_model = outside.path().join("escaped.gguf");
    fs::write(&outside_model, &valid_bytes).map_err(|source| LlmError::Io {
        context: "write outside gguf",
        source,
    })?;
    let link_path = root.path().join("link.gguf");
    symlink(&outside_model, &link_path).map_err(|source| LlmError::Io {
        context: "create test symlink",
        source,
    })?;
    assert!(
        validate_gguf_file(
            root.path(),
            Path::new("link.gguf"),
            &GgufLimits::default(),
            None,
        )
        .is_err()
    );

    // Pickle file inside root rejected
    fs::write(root.path().join("weights.pt"), b"pickle").map_err(|source| LlmError::Io {
        context: "write pickle",
        source,
    })?;
    assert!(matches!(
        validate_gguf_file(
            root.path(),
            Path::new("weights.pt"),
            &GgufLimits::default(),
            None,
        ),
        Err(LlmError::PickleFormatBanned { .. })
    ));

    Ok(())
}

// ============================================================================
// 5. 3-State 16 GB Apple Silicon RAM Lifecycle Coordinator tests
// ============================================================================

struct MockClock {
    now_ms: AtomicU64,
}

impl MockClock {
    fn new(start_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(start_ms),
        }
    }

    fn advance_ms(&self, delta_ms: u64) {
        self.now_ms.fetch_add(delta_ms, Ordering::SeqCst);
    }
}

impl LifecycleClock for MockClock {
    fn now_ms(&self) -> u64 {
        self.now_ms.load(Ordering::SeqCst)
    }
}

#[derive(Default)]
struct MockMemoryAdvice {
    madvise_ranges: Mutex<Vec<(usize, usize)>>,
    metal_states: Mutex<Vec<MetalPurgeableState>>,
}

impl MemoryAdviceHook for MockMemoryAdvice {
    fn advise_dontneed_region(&self, region: MappedWeightRegion) -> LlmResult<bool> {
        let Some((aligned_addr, aligned_len)) = align_madvise_range(region.addr(), region.len())
        else {
            return Ok(false);
        };
        self.madvise_ranges
            .lock()
            .map_err(|_| LlmError::LockPoisoned {
                context: "mock madvise_ranges",
            })?
            .push((aligned_addr, aligned_len));
        Ok(true)
    }

    fn set_metal_purgeable(&self, state: MetalPurgeableState) -> LlmResult<()> {
        self.metal_states
            .lock()
            .map_err(|_| LlmError::LockPoisoned {
                context: "mock metal_states",
            })?
            .push(state);
        Ok(())
    }
}

#[derive(Default)]
struct RecordingImmediateDispatcher {
    dispatches: AtomicUsize,
}

impl ReloadDispatcher for RecordingImmediateDispatcher {
    fn dispatch_reload(&self, task: Box<dyn FnOnce() + Send + 'static>) {
        self.dispatches.fetch_add(1, Ordering::SeqCst);
        task();
    }
}

#[test]
fn madvise_16kb_alignment_math_stays_strictly_interior() {
    let page = APPLE_SILICON_PAGE_SIZE;
    assert_eq!(page, 16_384);

    // Exact page-aligned 2-page region -> unchanged
    assert_eq!(
        align_madvise_range(page * 4, page * 2),
        Some((page * 4, page * 2))
    );

    // Unaligned start + end spanning 3 raw pages -> interior 1 complete page
    assert_eq!(
        align_madvise_range(page * 4 + 128, page * 2 + 64),
        Some((page * 5, page))
    );

    // Smaller than a single full interior page -> None
    assert_eq!(align_madvise_range(page * 4 + 1, page), None);
    assert_eq!(align_madvise_range(page * 4, page - 1), None);
    assert_eq!(align_madvise_range(page * 4, 0), None);

    // Overflow guard -> None
    assert_eq!(align_madvise_range(usize::MAX - 10, 4096), None);
}

#[test]
fn decode_pressure_flags_prioritizes_highest_severity() {
    assert_eq!(decode_pressure_flags(0), None);
    assert_eq!(
        decode_pressure_flags(0x1),
        Some(MemoryPressureLevel::Normal)
    );
    assert_eq!(
        decode_pressure_flags(0x2),
        Some(MemoryPressureLevel::Warning)
    );
    assert_eq!(
        decode_pressure_flags(0x4),
        Some(MemoryPressureLevel::Critical)
    );
    // Coalesced WARN + CRITICAL => Critical wins
    assert_eq!(
        decode_pressure_flags(0x1 | 0x2 | 0x4),
        Some(MemoryPressureLevel::Critical)
    );
    assert_eq!(
        decode_pressure_flags(0x1 | 0x2),
        Some(MemoryPressureLevel::Warning)
    );
}

#[test]
fn lifecycle_coordinator_enforces_idle_thresholds_pressure_escalation_and_hotkey_wake()
-> LlmResult<()> {
    let backend = Arc::new(Mutex::new(DeterministicCleanupBackend::new()));
    let clock = Arc::new(MockClock::new(1_000));
    let advice = Arc::new(MockMemoryAdvice::default());
    let dispatcher = Arc::new(RecordingImmediateDispatcher::default());

    let coordinator = Arc::new(MemoryLifecycleCoordinator::new(
        Arc::clone(&backend),
        Arc::clone(&clock),
        advice.clone(),
        Arc::clone(&dispatcher),
        LifecycleConfig::default(),
    )?);

    // Register a synthetic weight buffer spanning > 2 Apple Silicon 16 KB pages.
    let mut backing = vec![0_u8; APPLE_SILICON_PAGE_SIZE * 3];
    let ptr = NonNull::new(backing.as_mut_ptr()).ok_or(LlmError::InferenceFailed {
        context: "test vec ptr",
        detail: "null pointer".to_owned(),
    })?;
    // SAFETY: `backing` lives until the end of this test and outlives all mock advice calls.
    let region = unsafe { MappedWeightRegion::from_raw_parts(ptr, backing.len()) };
    coordinator.register_weight_region(region)?;

    assert_eq!(coordinator.ram_state()?, RamState::Active);

    // 89.999 s idle -> still Active
    clock.advance_ms(DEFAULT_STANDBY_IDLE_MS - 1);
    assert_eq!(coordinator.poll_idle_transitions()?, RamState::Active);

    // 90.000 s idle -> Standby + 16 KB MADV_DONTNEED + Metal Volatile
    clock.advance_ms(1);
    assert_eq!(coordinator.poll_idle_transitions()?, RamState::Standby);
    {
        let ranges = advice
            .madvise_ranges
            .lock()
            .map_err(|_| LlmError::LockPoisoned {
                context: "assert madvise_ranges",
            })?;
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].0 % APPLE_SILICON_PAGE_SIZE, 0);
        assert_eq!(ranges[0].1 % APPLE_SILICON_PAGE_SIZE, 0);
        assert!(ranges[0].1 >= APPLE_SILICON_PAGE_SIZE * 2);
    }
    {
        let states = advice
            .metal_states
            .lock()
            .map_err(|_| LlmError::LockPoisoned {
                context: "assert metal_states",
            })?;
        assert_eq!(states.last().copied(), Some(MetalPurgeableState::Volatile));
    }

    // 299.999 s idle -> still Standby
    clock.advance_ms((DEFAULT_DEEP_SLEEP_IDLE_MS - DEFAULT_STANDBY_IDLE_MS) - 1);
    assert_eq!(coordinator.poll_idle_transitions()?, RamState::Standby);

    // 300.000 s idle -> DeepSleep + Metal Empty
    clock.advance_ms(1);
    assert_eq!(coordinator.poll_idle_transitions()?, RamState::DeepSleep);

    // on_hotkey_down() triggers async reload back to Active + Metal NonVolatile
    let woke = coordinator.on_hotkey_down()?;
    assert!(woke);
    assert_eq!(dispatcher.dispatches.load(Ordering::SeqCst), 1);
    assert_eq!(coordinator.ram_state()?, RamState::Active);

    // Repeated hotkey while already Active does not dispatch redundant reload
    assert!(!coordinator.on_hotkey_down()?);
    assert_eq!(dispatcher.dispatches.load(Ordering::SeqCst), 1);

    // Immediate pressure escalation: Warning -> Standby, Critical -> DeepSleep
    // Because DeepSleep cleared stale weight regions earlier, transitioning back to Standby
    // without re-registering must NOT invoke `madvise` on the old unmapped region!
    assert_eq!(
        coordinator.handle_memory_pressure(MemoryPressureLevel::Warning)?,
        RamState::Standby
    );
    {
        let ranges = advice
            .madvise_ranges
            .lock()
            .map_err(|_| LlmError::LockPoisoned {
                context: "assert stale regions cleared after deep sleep",
            })?;
        assert_eq!(ranges.len(), 1);
    }
    assert_eq!(
        coordinator.handle_memory_pressure(MemoryPressureLevel::Critical)?,
        RamState::DeepSleep
    );
    // Normal does not spuriously wake DeepSleep without user hotkey
    assert_eq!(
        coordinator.handle_memory_pressure(MemoryPressureLevel::Normal)?,
        RamState::DeepSleep
    );
    // Hotkey wakes from Critical DeepSleep cleanly
    assert!(coordinator.on_hotkey_down()?);
    assert_eq!(coordinator.ram_state()?, RamState::Active);

    // Live macOS DISPATCH_SOURCE_TYPE_MEMORYPRESSURE monitor creates & drops cleanly without leaks
    let monitor = MemoryPressureMonitor::start(|_level| {})?;
    drop(monitor);
    let attached = coordinator.attach_macos_pressure_monitor()?;
    drop(attached);

    Ok(())
}

#[test]
fn deterministic_command_mode_transforms_bullets_numbered_snake_camel_and_code_block()
-> LlmResult<()> {
    use owo_dictation::ProfileSignals;
    use owo_llm::apply_deterministic_command_transform;

    // 1. Direct deterministic command transform coverage.
    assert_eq!(
        apply_deterministic_command_transform(
            "Pin versions, run clippy, and verify zero network crates.",
            "rewrite as bullets"
        )
        .as_deref()
        .map(String::as_str),
        Some("- Pin versions\n- Run clippy\n- Verify zero network crates")
    );
    assert_eq!(
        apply_deterministic_command_transform(
            "first check logs; second run tests; third open PR",
            "turn into a numbered list"
        )
        .as_deref()
        .map(String::as_str),
        Some("1. First check logs\n2. Second run tests\n3. Third open PR")
    );
    assert_eq!(
        apply_deterministic_command_transform("AudioRingBuffer", "convert to snake_case")
            .as_deref()
            .map(String::as_str),
        Some("audio_ring_buffer")
    );
    assert_eq!(
        apply_deterministic_command_transform("audio_ring_buffer", "convert to camelCase")
            .as_deref()
            .map(String::as_str),
        Some("audioRingBuffer")
    );
    assert_eq!(
        apply_deterministic_command_transform("cargo test --workspace", "wrap in rust code block")
            .as_deref()
            .map(String::as_str),
        Some("```rust\ncargo test --workspace\n```")
    );

    // 2. End-to-end Command Mode via DictationPipeline (including AgentPrompt inside terminal!)
    //    + DeterministicCleanupBackend + 7-layer guard acceptance.
    let pipeline = DictationPipeline::with_seams(
        SnippetEngine::compile(Vec::new())?,
        PhoneticIndex::build(Vec::new())?,
        Arc::new(FixedClock {
            year: 2026,
            month: 12,
            day: 4,
        }),
        Arc::new(FixedRandom([0xAB, 0xCD, 0xEF, 0x01])),
        PipelineConfig::default(),
    );
    let mut backend = DeterministicCleanupBackend::new();
    let _ = backend.warm_static_prefix(STATIC_SYSTEM_PROMPT)?;

    let agent_ctx = AppContext::new(
        "dev.constdecimalserrno.owo-mux",
        "OwO Mux",
        ToneProfile::Technical,
        Some("cargo clippy --workspace".to_owned()),
        None,
        false,
    )?;
    let agent_signals = ProfileSignals {
        coding_agent_process: Some("claude"),
        ..ProfileSignals::default()
    };

    let prepared = pipeline.prepare_turn_with_signals(
        "wrap in a bash code block",
        &agent_ctx,
        &agent_signals,
        &[],
        true,
    )?;
    let turn = match &prepared {
        PreparedTurn::NeedsLlm(t) => t,
        PreparedTurn::Bypassed(_) => {
            return Err(LlmError::InferenceFailed {
                context: "command mode test",
                detail: "expected NeedsLlm for AgentPrompt Command Mode".to_owned(),
            });
        }
    };
    let req = CleanupRequest::from_prompt_bundle(&turn.prompt);
    let resp = backend.rewrite_with_pld(&req)?;
    let finalized = pipeline.finalize_turn(prepared, resp.text.as_str())?;
    assert_eq!(finalized.path, ExecutionPath::LlmAccepted);
    assert!(finalized.violations.is_empty());
    assert_eq!(
        finalized.expose_text(),
        "```bash\ncargo clippy --workspace\n```"
    );

    Ok(())
}
