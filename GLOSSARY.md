# OwO Speak Glossary

Canonical domain vocabulary for **OwO Speak** (`OwO-Workshop/owo-speak`). Use these exact terms in code, tickets, PRs, and documentation.

- **OwO Speak:** The 100% local, open-source, M-series Apple Silicon dictation and meeting transcription product in **The OwO Line**.
- **Dictation Mode:** Short-form voice-to-text triggered by holding `Fn` (push-to-talk) or double-tapping `Fn` (hands-free toggle), producing cleaned text injected at the active cursor.
- **Meeting Mode:** Long-form dual-channel session capturing local microphone (`Me`) and remote system/app audio (`Others`) via Core Audio Process Taps into a clean, timestamped local transcript (no AI summaries).
- **Command Mode:** Voice rewrite mode triggered on highlighted text (e.g., `Fn+Cmd`) that transforms the selection in place.
- **OwO Pill:** The floating, non-activating `#101113` `NSPanel` HUD (`NSGlassEffectView` on macOS 26) showing a left `×` cancel button, center 120 Hz Metal `o w o` waveform, and right `#ECEAE4` `✓` commit button.
- **Pre-Roll Ring:** Fixed-capacity in-RAM circular audio buffer (300–500 ms at 16 kHz mono) ensuring zero clipped first syllables on hotkey press.
- **Core XPC (`owo-core.xpc`):** App-Sandboxed (`com.apple.security.app-sandbox = true`), zero-network macOS XPC service executing ANE ASR and local LLM cleanup inference.
- **UI Shim (`owo-ui`):** Thin, non-sandboxed, zero-network macOS headless host process handling the `OwO Pill`, `CGEventTap` hotkeys, `AXUIElement` context, audio capture, DSP/VAD, the text-guard dictation pipeline, transcript persistence, and transient clipboard paste.
- **Model Fetcher (`owo-fetch`):** Ephemeral, zero-TCC model downloader that verifies pinned SHA-256 digests and writes precompiled `.mlmodelc` / `safetensors` / GGUF weights into the owned model directory before exiting.
- **Models Dir:** `~/Library/Containers/dev.constdecimalserrno.owo-speak.core/Data/Library/Application Support/owo-speak/models` - the `owo-core.xpc` container dir, the only place the sandboxed XPC can read and hand to the ANE (`com.apple.aned.read-only`). `owo-fetch` installs there by default; eval and `doctor` read it too. Override with `OWO_SPEAK_MODELS_DIR`.
- **CleanupBackend:** Narrow Rust trait abstracting the local dictation-cleanup LLM (prefill prefix, KV truncate, batch argmax / Prompt Lookup Decoding, KV wipe). Prototype on `llama-cpp-2`; v1.0 on hand-rolled pure-Rust + MSL `owo-qwen3-metal`.
- **Prompt Lookup Decoding (PLD):** Parameter-free n-gram self-speculative decoding matching candidate tokens against the raw ASR transcript for 2.5–4× lossless decode speedup with 0 extra RAM.
- **Sentinel Snippet:** Two-phase deterministic snippet expansion (`aho-corasick`) replacing spoken triggers with `«SNIP_N»` before LLM cleanup and re-hydrating exact payloads after.
- **Phonetic RAG:** Sub-millisecond Double Metaphone + SymSpell lookup retrieving at most 12 sound-alike custom dictionary or repo-symbol candidates for the cleanup LLM user turn.
- **Transcript Store:** Standalone `0700`/`0600` `owoe-v1` `AES-256-GCM` AEAD-encrypted local directory (`~/Library/Application Support/owo/speak/vault/transcripts/`) holding `*.owoe` records and `index.enc` sealed with a macOS Keychain (`WhenUnlockedThisDeviceOnly`) key, exposed to **OwO Mux** only through the `getpeereid()`-authenticated `~/Library/Application Support/owo/speak/control.sock` query interface (zero plaintext transcripts on disk).
- **Zero-Edit Rate (ZER) & AMEND:** Primary Wispr-parity evaluation metrics — % of dictations usable with zero edits, and mean % character edits required to make output ready to send.
- **False-Slip Rate:** % of utterances where a custom-dictionary entry is erroneously substituted for a phonetically similar ordinary word.
