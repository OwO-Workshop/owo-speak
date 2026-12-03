# `owo-dictation`

Pure-Rust, zero-network dictation intelligence library for **OwO Speak** (`OwO-Workshop/owo-speak`).

## Responsibilities

- **`snippets`**: Two-phase `aho-corasick` (`LeftmostLongest`) Sentinel Snippets — `<1 ms` standalone bypass, punctuation-resilient inline `«SNIP_N»` substitution with strict word boundaries, and deterministic post-LLM hydration (`{{date}}`, `{{iso_date}}`).
- **`phonetic_rag`**: Sub-millisecond Double Metaphone + SymSpell (`<= 2` edits) retriever over personal dictionary entries and de-compounded code symbols/file paths with hybrid reranking and anti-false-slip filtering.
- **`profiles`**: Frontmost application classification (`Chat`, `EmailBody`, `EmailSubject`, `IdeCode`, `Terminal`, `NotesDocs`, `AiPrompt`, `Search`, `Default`), compact user-turn `STYLE:` headers, and deterministic post-rules (including unconditional `\n`/`\r` stripping for terminals).
- **`fast_path`**: Deterministic `<1 ms` clean-utterance bypass classifier.
- **`prompt`**: Byte-for-byte immutable KV-cacheable `STATIC_SYSTEM_PROMPT`, Unicode hygiene stripping, bounded context capping (`<= 1,024` chars), dictionary sanitization, and per-request `getrandom` XML spotlighting + optional datamarking.
- **`guard`**: Critical-path (`PROG-099`) pure 7-layer anti-chatbot & prompt-injection verifier plus deterministic regex-clean fallback.
- **`pipeline`**: `DictationPipeline::prepare_turn` / `finalize_turn` orchestrating the pre-pass, spotlighted prompt assembly, verification, post-rules, and sentinel hydration with `[REDACTED]` `Debug` and drop zeroization.

## Seams

| Seam | Trait / Boundary | Real | Sim / Test |
|---|---|---|---|
| Wall clock (`{{date}}`, `{{iso_date}}`) | `snippets::Clock` | `snippets::SystemClock` | `snippets::FixedClock` |
| Spotlighting CSPRNG delimiter tags | `prompt::RandomSource` | `prompt::OsRandomSource` (`getrandom`) | Deterministic test `RandomSource` |
| Frontmost app & Accessibility metadata | `owo_core::AppContext` + `profiles::ProfileSignals` | Captured by `owo-macos` | Constructed in memory |
| Cleanup LLM execution | `PreparedTurn` / `llm_output: &str` | `owo-llm` (`CleanupBackend`) | Direct string injection in tests |
