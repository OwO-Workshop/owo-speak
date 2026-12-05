# `owo-asr`

100% local Apple Silicon (`aarch64-apple-darwin`, macOS 15/26+) speech-to-text engine for **OwO Speak**.

## Seams (`PROG-035` / `PROG-036`)

- **`AsrBackend`** (`src/types.rs`): narrow `Send` trait (`transcribe_segment`, `supports_hotwords`, `backend_name`) with validated, zeroizing `AsrRequest` and redacted `AsrTranscript` / `AsrSegment` / `WordSpan`.
- **`ProgressiveAsrSession`** (`src/session.rs`): ingests streaming 16 kHz mono frames + `owo_audio::VadDecision` markers, dispatches completed clauses asynchronously on `>= 250 ms` pauses or `10 s` lowest-energy max-window splits, and drains only the trailing tail on `finalize()` (`< 100 ms` release budget).
- **`HallucinationFilter`** (`src/filter.rs`): pre-ASR silence/non-speech gate (`0.0%` output on silence/noise) and post-ASR Bag-of-Hallucinations + repetition-loop suppressor aligned with `owo-eval` S2 gates.
- **`FixtureAsrBackend`** (`src/fixture.rs`): always-compiled deterministic sim backend for headless CI and `owo-eval`.
- **`validate_mlmodelc_bundle`** (`src/model_path.rs`): App Sandbox `com.apple.aned.read-only` approved-root validator rejecting `..` traversal, symlinks (`openat` + `O_NOFOLLOW`), `/tmp` paths, uncompiled `.mlpackage`/`.mlmodel` inputs, and pickle artifacts.
- **`CoreMlRuntime` / `CoreMlParakeetBackend`** (`src/coreml_ane.rs`, feature `coreml-ane`): public `CoreML.framework` Swift shim (`swift/coreml_ane_shim.swift`) enforcing `MLComputeUnits.cpuAndNeuralEngine` (`= 3`), `MLOptimizationHints.specializationStrategy = .fastPrediction`, and one transcription at a time per model set; drives the upstream FluidInference `Preprocessor`/`Encoder`/`Decoder`/`JointDecision` export with greedy TDT decoding.
- **`AppleSpeechRuntime` / `AppleSpeechBackend`** (`src/apple_speech.rs`, feature `apple-speech-macos26`): `@available(macOS 26.0, *)` `SpeechAnalyzer` + `DictationTranscriber` shim (`swift/apple_speech_shim.swift`) with `AnalysisContext.contextualStrings` (`<= 100` terms). It reserves the locale through `AssetInventory.reserve(locale:)` only once the locale's assets are already installed, so it never starts a download. It fails closed with `AsrError::BackendUnavailable` when unsupported or missing local assets.

## Verification

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings -D clippy::let_underscore_must_use
cargo test -p owo-asr --locked
cargo check -p owo-asr --all-features --locked
cargo test -p owo-asr --all-features --locked
```
