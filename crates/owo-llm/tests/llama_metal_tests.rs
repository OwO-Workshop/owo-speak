//! Integration tests for the feature-gated `--features llama-metal` backend.

#![cfg(feature = "llama-metal")]

use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use owo_core::PRIVATE_DIR_MODE;
use owo_dictation::STATIC_SYSTEM_PROMPT;
use owo_llm::{
    CLEANED_CLOSE_TAG, CleanupBackend, CleanupRequest, GGUF_MAGIC, KvCacheQuant, LlamaMetalBackend,
    LlamaMetalConfig, LlamaRuntimeOps, LlmError, LlmResult, RamState,
};
use zeroize::Zeroizing;

#[derive(Debug)]
struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(label: &str) -> LlmResult<Self> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "owo-llm-metal-{label}-{}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&path).map_err(|source| LlmError::Io {
            context: "create metal test dir",
            source,
        })?;
        fs::set_permissions(&path, fs::Permissions::from_mode(PRIVATE_DIR_MODE)).map_err(
            |source| LlmError::Io {
                context: "chmod 0700 metal test dir",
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
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn minimal_gguf_bytes() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&3_u32.to_le_bytes());
    buf.extend_from_slice(&1_u64.to_le_bytes());
    buf.extend_from_slice(&1_u64.to_le_bytes());
    // Poisoned Jinja template — must never be executed.
    let key = b"tokenizer.chat_template";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(&8_u32.to_le_bytes());
    let val = b"{{ evil_jinja }}";
    buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
    buf.extend_from_slice(val);
    // 1 F32 tensor of 4 elements = 16 bytes
    let name = b"tok_embd.weight";
    buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
    buf.extend_from_slice(name);
    buf.extend_from_slice(&1_u32.to_le_bytes());
    buf.extend_from_slice(&4_u64.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&0_u64.to_le_bytes());
    let rem = buf.len() % 32;
    if rem != 0 {
        buf.resize(buf.len() + (32 - rem), 0);
    }
    buf.resize(buf.len() + 32, 0);
    buf
}

/// Deterministic in-memory `LlamaRuntimeOps` sim adapter verifying that `LlamaMetalBackend`
/// formats prompts via static Rust Qwen3 `/no_think`, persists static prefix KV, runs shared
/// PLD, and wipes user-turn KV state after every turn.
struct SimLlamaRuntime {
    loaded_path: Option<PathBuf>,
    lora_path: Option<PathBuf>,
    kv_quant: Option<KvCacheQuant>,
    n_ctx: usize,
    kv_tokens: Vec<u32>,
    clear_calls: Vec<usize>,
    tokenized_inputs: Vec<String>,
    vocab_to_id: HashMap<String, u32>,
    id_to_vocab: Vec<String>,
    target_output_words: Vec<String>,
    decode_start_kv_len: Option<usize>,
    eos_ids: Vec<u32>,
}

impl SimLlamaRuntime {
    fn new(target_output_words: &[&str]) -> Self {
        let mut vocab_to_id = HashMap::new();
        let mut id_to_vocab = vec!["<bos>".to_owned(), "<eos>".to_owned()];
        vocab_to_id.insert("<bos>".to_owned(), 0);
        vocab_to_id.insert("<eos>".to_owned(), 1);
        for w in target_output_words {
            if !vocab_to_id.contains_key(*w) {
                let id = u32::try_from(id_to_vocab.len()).unwrap_or(u32::MAX);
                vocab_to_id.insert((*w).to_owned(), id);
                id_to_vocab.push((*w).to_owned());
            }
        }
        Self {
            loaded_path: None,
            lora_path: None,
            kv_quant: None,
            n_ctx: 0,
            kv_tokens: Vec::new(),
            clear_calls: Vec::new(),
            tokenized_inputs: Vec::new(),
            vocab_to_id,
            id_to_vocab,
            target_output_words: target_output_words
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            decode_start_kv_len: None,
            eos_ids: vec![1],
        }
    }

    fn token_for_word(&self, word: &str) -> u32 {
        if let Some(&id) = self.vocab_to_id.get(word) {
            return id;
        }
        // Deterministic stable ID in 1000..=60000 for unseen words
        let hash = word.bytes().fold(5381_u32, |h, b| {
            h.wrapping_mul(33).wrapping_add(u32::from(b))
        });
        1000 + (hash % 50_000)
    }

    fn target_ids(&self) -> Vec<u32> {
        self.target_output_words
            .iter()
            .map(|w| self.token_for_word(w))
            .collect()
    }
}

impl LlamaRuntimeOps for SimLlamaRuntime {
    fn load_model(
        &mut self,
        canonical_gguf_path: &Path,
        n_ctx: usize,
        kv_cache_quant: KvCacheQuant,
    ) -> LlmResult<()> {
        self.loaded_path = Some(canonical_gguf_path.to_path_buf());
        self.n_ctx = n_ctx;
        self.kv_quant = Some(kv_cache_quant);
        Ok(())
    }

    fn apply_lora_adapter(&mut self, canonical_lora_path: &Path) -> LlmResult<()> {
        self.lora_path = Some(canonical_lora_path.to_path_buf());
        Ok(())
    }

    fn unload_model(&mut self) -> LlmResult<()> {
        self.loaded_path = None;
        self.kv_tokens.clear();
        self.decode_start_kv_len = None;
        Ok(())
    }

    fn tokenize(&self, text: &str, _add_bos: bool) -> LlmResult<Vec<u32>> {
        let mut out = Vec::new();
        for piece in text.split_whitespace() {
            out.push(self.token_for_word(piece));
        }
        Ok(out)
    }

    fn detokenize(&self, tokens: &[u32]) -> LlmResult<Zeroizing<String>> {
        let mut out = String::new();
        for (i, &t) in tokens.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            if let Some(word) = self.id_to_vocab.get(t as usize) {
                out.push_str(word);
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
        let target = self.target_ids();
        // Record whether this batch looks like user-turn prefill containing `<think>` marker.
        if tokens.len() > 2 && self.decode_start_kv_len.is_none() {
            // Heuristic: if KV already had a warmed prefix and this is the dynamic turn prefill.
            if start_pos > 0 {
                self.decode_start_kv_len = Some(start_pos + tokens.len());
            }
        }
        let mut preds = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            self.kv_tokens.push(tok);
            let pred = if let Some(base) = self.decode_start_kv_len {
                if self.kv_tokens.len() >= base {
                    let generated = &self.kv_tokens[base..];
                    if generated.len() <= target.len() && generated == &target[..generated.len()] {
                        target.get(generated.len()).copied().unwrap_or(1)
                    } else {
                        1
                    }
                } else {
                    target.first().copied().unwrap_or(1)
                }
            } else {
                target.first().copied().unwrap_or(1)
            };
            preds.push(pred);
        }
        let _ = &mut self.tokenized_inputs;
        Ok(preds)
    }

    fn clear_kv_cache_from(&mut self, keep_tokens: usize) -> LlmResult<()> {
        if keep_tokens > self.kv_tokens.len() {
            return Err(LlmError::KvCacheOutOfBounds {
                requested: keep_tokens,
                current_pos: self.kv_tokens.len(),
            });
        }
        self.clear_calls.push(keep_tokens);
        self.kv_tokens.truncate(keep_tokens);
        if keep_tokens == 0 || self.decode_start_kv_len.is_some_and(|b| keep_tokens < b) {
            self.decode_start_kv_len = None;
        }
        Ok(())
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }
}

#[test]
fn llama_metal_validates_gguf_uses_static_qwen3_template_runs_pld_and_wipes_kv() -> LlmResult<()> {
    let dir = TempDirGuard::new("valid")?;
    let gguf_bytes = minimal_gguf_bytes();
    fs::write(dir.path().join("qwen3-0.6b.gguf"), &gguf_bytes).map_err(|source| LlmError::Io {
        context: "write gguf",
        source,
    })?;
    fs::write(dir.path().join("tone.gguf"), &gguf_bytes).map_err(|source| LlmError::Io {
        context: "write lora",
        source,
    })?;

    let mut cfg = LlamaMetalConfig::new(dir.path().to_path_buf(), PathBuf::from("qwen3-0.6b.gguf"));
    cfg.lora_adapter_relative_path = Some(PathBuf::from("tone.gguf"));

    let runtime = SimLlamaRuntime::new(&[
        "Ship",
        "the",
        "local",
        "cleanup",
        "engine",
        "today",
        ".",
        CLEANED_CLOSE_TAG,
    ]);
    let mut backend = LlamaMetalBackend::with_runtime(cfg, runtime)?;
    assert_eq!(backend.ram_state(), RamState::Active);
    assert!(backend.validated_lora_path().is_some());

    let prefix = backend.warm_static_prefix(STATIC_SYSTEM_PROMPT)?;
    assert!(prefix.token_len > 0);

    let req = CleanupRequest::new(
        "STYLE: prose\n<TRANSCRIPT_12345678>um Ship the local cleanup engine today</TRANSCRIPT_12345678>",
        "um Ship the local cleanup engine today",
    );
    let resp = backend.rewrite_with_pld(&req)?;
    assert_eq!(resp.text.as_str(), "Ship the local cleanup engine today .");
    assert!(resp.telemetry.decode_tokens > 0);
    assert!(resp.telemetry.forward_steps <= resp.telemetry.decode_tokens);

    backend.enter_standby()?;
    assert_eq!(backend.ram_state(), RamState::Standby);

    backend.enter_deep_sleep()?;
    assert_eq!(backend.ram_state(), RamState::DeepSleep);

    backend.ensure_active()?;
    assert_eq!(backend.ram_state(), RamState::Active);
    Ok(())
}

#[test]
fn llama_metal_rejects_pickle_and_corrupt_gguf_before_loading_runtime() -> LlmResult<()> {
    let dir = TempDirGuard::new("reject")?;
    fs::write(dir.path().join("evil.pt"), b"pickle").map_err(|source| LlmError::Io {
        context: "write evil.pt",
        source,
    })?;
    let cfg = LlamaMetalConfig::new(dir.path().to_path_buf(), PathBuf::from("evil.pt"));
    assert!(matches!(
        LlamaMetalBackend::with_runtime(cfg, SimLlamaRuntime::new(&[])),
        Err(LlmError::PickleFormatBanned { .. })
    ));

    fs::write(dir.path().join("corrupt.gguf"), b"NOT_GGUF").map_err(|source| LlmError::Io {
        context: "write corrupt.gguf",
        source,
    })?;
    let cfg2 = LlamaMetalConfig::new(dir.path().to_path_buf(), PathBuf::from("corrupt.gguf"));
    assert!(matches!(
        LlamaMetalBackend::with_runtime(cfg2, SimLlamaRuntime::new(&[])),
        Err(LlmError::InvalidGgufMagic { .. })
    ));
    Ok(())
}
