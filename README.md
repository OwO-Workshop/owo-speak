# OwO Speak

100% local, open-source, privacy-first voice dictation and raw meeting transcription built exclusively for **Apple Silicon M-series Macs** (`aarch64-apple-darwin`, macOS 15/26+).

Part of [**The OwO Line**](https://github.com/OwO-Workshop/owo-spec) by [`constdecimalserrno`](https://constdecimalserrno.dev/). Free and open source forever under **Apache-2.0** (No CLA).

## What It Does

- **Wispr-Style Local Dictation:** Hold `Fn` (push-to-talk) or double-tap `Fn` (hands-free toggle). Speaks through a sleek floating `#101113` non-activating **OwO Pill** (`×` cancel · 120 Hz `o w o` waveform · `✓` commit) and pastes polished text at your cursor in ~150–275 ms — zero cloud uploads.
- **Smart Local Cleanup (No Chatbot Drift):** Strips fillers (`um`/`uh`), resolves mid-sentence self-corrections (*"meet at 3, wait no 4:30"*), formats lists/numbers/dates, respects your personal dictionary and voice snippets, and adapts to the active app — guarded by a 7-layer anti-chatbot & prompt-injection defense.
- **Raw Meeting Transcription (No Summaries):** Start/stop a meeting to capture both local microphone (`Me`) and remote system audio (`Others`) via native macOS **Core Audio Process Taps** (zero Screen Recording permission, zero virtual audio drivers) into clean, timestamped local transcripts.
- **Three-Fabric Apple Silicon Architecture:** CPU (`objc2-core-audio` AUHAL + `vDSP` + `earshot` VAD) + Apple Neural Engine (CoreML Parakeet TDT 0.6B + 110M CTC spotter) + Metal GPU (`Qwen3` cleanup + Prompt Lookup Decoding).
- **Provably Zero-Network Core:** Audio, ASR, and LLM cleanup run inside an App-Sandboxed XPC service (`owo-core.xpc`) with **no network entitlements** — verified by XNU Seatbelt, `cargo-deny`, `cargo-auditable`, and `codesign`.
- **Standalone First, OwO Mux Ready:** Works completely standalone; persists AEAD-encrypted transcripts (`*.owot` + `index.enc`, Keychain-backed key, zero plaintext on disk) and exposes an opt-in, `getpeereid()`-authenticated local query socket (`control.sock`) so [**OwO Mux**](https://github.com/OwO-Workshop/owo-mux) can optionally display a `Transcripts` tab and copy snippets.

## Research & Architecture Docs

See [`docs/research/README.md`](docs/research/README.md) for all 15 primary-source research reports (Apple Silicon ANE, Metal 4 / custom MSL `owo-qwen3-metal`, macOS 26 SDK & Seatbelt verification, Core Audio Process Taps, zero-trust security, and the Wispr-parity evaluation harness).

## License

Licensed under the [Apache License, Version 2.0](LICENSE). No CLA (`Inbound = Outbound`). See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [TRADEMARK.md](TRADEMARK.md).
