# `owo-llm`

Zero-network Apple Silicon (`aarch64-apple-darwin`) local cleanup LLM orchestration and inference crate for **OwO Speak** (`OwO-Workshop/owo-speak`).

## Responsibilities

- **`backend`**: Narrow, backend-agnostic `CleanupBackend` (`warm_static_prefix`, `truncate_kv`, `rewrite_with_pld`, `zero_kv_cache`, `ram_state`, `enter_standby`, `enter_deep_sleep`, `ensure_active`) and `TokenStepBackend` seams, `[REDACTED]` zeroizing request/response types, checked `compute_max_tokens`, and hardcoded static Rust Qwen3 `/no_think` prompt formatters (zero GGUF Jinja evaluation).
- **`pld`**: Generic pure-Rust, zero-extra-RAM Prompt Lookup Decoding (`n = 3` fallback `n = 2`, `draft_k` default `12` in `8..=16`, greedy `temp = 0.0`, EOS/`</cleaned>` stop, O(1) KV rollback) shared across `llama-metal` and future `owo-qwen3-metal` (`SPEAK-13`).
- **`deterministic`**: Always-compiled zero-weight `DeterministicCleanupBackend` (filler stripping preserving semantic `"like"`, stutter collapse, mid-sentence self-repairs, basic ITN/punctuation/capitalization, `«SNIP_N»` preservation, KV/RAM lifecycle).
- **`gguf_validate`**: Always-compiled safe-Rust GGUF binary pre-validator enforcing `0700` model roots, `O_NOFOLLOW`, symlink-escape and `..` refusal, hard Python pickle ban (`.pt`/`.pth`/`.bin`/`.ckpt`), header/metadata/tensor bounds with checked arithmetic, and optional exact byte-size + constant-time SHA-256 manifest verification.
- **`llama_metal`** (`--features llama-metal`): Security-hardened `llama.cpp` Metal prototype wired through `gguf_validate`, static Qwen3 `/no_think` formatting, persistent static KV prefix caching, shared PLD decoding, optional LoRA adapter validation, and post-turn KV wipe.
- **`lifecycle`**: 3-state 16 GB Apple Silicon RAM lifecycle coordinator (`Active` 0–90 s → `Standby` 90 s–5 min or `.warning` with 16 KB-aligned `MADV_DONTNEED` + Metal volatile hook → `DeepSleep` > 5 min or `.critical` dropping weights → `on_hotkey_down()` `QOS_CLASS_USER_INITIATED` async reload) wired to macOS `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`.

## Seams

| Seam | Trait / Boundary | Real | Sim / Test |
|---|---|---|---|
| Local cleanup LLM | `backend::CleanupBackend` | `llama_metal::LlamaMetalBackend` / `owo-qwen3-metal` (`SPEAK-13`) | `deterministic::DeterministicCleanupBackend` |
| Token-step speculative engine | `backend::TokenStepBackend` | `LlamaMetalBackend` / `owo-qwen3-metal` | Deterministic oracle mock in `tests/llm_tests.rs` |
| Native `libllama` C-ABI | `llama_metal::LlamaRuntimeOps` | `llama_metal::DynamicLibLlama` (`dlopen`) | `SimLlamaRuntime` in `tests/llama_metal_tests.rs` |
| Monotonic lifecycle clock | `lifecycle::LifecycleClock` | `lifecycle::SystemLifecycleClock` | Atomic `MockClock` in `tests/llm_tests.rs` |
| OS page & Metal purgeability | `lifecycle::MemoryAdviceHook` | `lifecycle::OsMemoryAdvice` (`madvise`) | `MockMemoryAdvice` in `tests/llm_tests.rs` |
| Async wake reload queue | `lifecycle::ReloadDispatcher` | `lifecycle::GcdUserInitiatedDispatcher` (`QOS_CLASS_USER_INITIATED`) | `RecordingImmediateDispatcher` in `tests/llm_tests.rs` |
