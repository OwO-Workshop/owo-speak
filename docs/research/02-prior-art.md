# Open-Source & Local-First Alternatives to Wispr Flow (2025–2026 Landscape)

## 1. Wispr Flow Feature Baseline

Wispr Flow ([wisprflow.ai](https://wisprflow.ai)) is a cloud-only ($15/mo) system-wide dictation tool whose UX bar rests on six pillars:
1. **Low end-to-end latency**: typically <2 s from key release to formatted text insertion.
2. **Self-correction & disfluency cleanup**: strips fillers (*um/uh*), resolves mid-sentence backtracking (*"meet at 2... actually 3"* → *"meet at 3"*), auto-punctuates/formats.
3. **Automatic app-context awareness**: detects active app & surrounding text (casual in Slack, formal in Mail, camelCase/file names/CLI syntax in IDEs like Cursor/Windsurf) without manual mode switching; suppresses capture in password/sensitive fields.
4. **Command Mode**: dedicated shortcut (`Fn+Ctrl`) to rewrite highlighted text in-place or execute spoken edits/drafts.
5. **Personal dictionary & snippets**: auto-learns manual user corrections, stores jargon/acronyms, expands short spoken cues into full templates.
6. **UX polish**: zero-config install, unobtrusive floating pill/overlay, reliable cursor auto-paste across apps.

---

## 2. Master Comparison Table

| Project | Stack | License | Platforms | Local ASR Engines | Local LLM Post-Processing | App Context | Command Mode | Dict / Snippets | Primary Source |
|---|---|---|---|---|---|---|---|---|---|
| **Handy** | Rust + Tauri v2 + React/TS | MIT | macOS, Win, Linux | Whisper (`whisper.cpp`), Parakeet V3/Ultra (`transcribe-rs`), Silero VAD | Optional external (Ollama / `llama.cpp` server / Apple Intel / BYOK); not embedded | No (issues/proposals only) | No (CLI flags only) | Custom Words hint list; no snippets | [cjpais/Handy](https://github.com/cjpais/Handy) |
| **VoiceInk** | Native Swift (macOS 14.4+) | GPL-3.0 (paid notarized binary $25–$49) | macOS only | `whisper.cpp`, Parakeet via FluidAudio, `TranscribeCpp` (GGUF) | Yes: local VoiceInk Refine (Apple Silicon 16GB+), Ollama, or BYOK | Yes: auto-switch Modes by app/URL + selected text, clipboard, Vision OCR | Partial: *Rewrite* & *Assistant* Modes (mode-based) | Yes: personal dict, auto-learning, text replacements | [Beingpax/VoiceInk](https://github.com/Beingpax/VoiceInk) · [tryvoiceink.com](https://tryvoiceink.com) |
| **Whispering (Epicenter)** | Rust + Tauri + Svelte 5/TS | AGPL-3.0-or-later (formerly MIT) | macOS, Win, Linux | `transcribe-rs` (Whisper, Parakeet TDT v3 INT8 ONNX, Moonshine) + cloud APIs | Yes: "Transformations" via Ollama or cloud BYOK; not embedded | No (manual `initial_prompt` only) | Partial: custom Transformation pipelines | Manual prompt hints; no auto-learning dict | [EpicenterHQ/epicenter](https://github.com/EpicenterHQ/epicenter) · [braden-w/whispering](https://github.com/braden-w/whispering) |
| **OpenWhispr** | Electron + React 19/TS + SQLite | MIT (freemium cloud sync) | macOS, Win, Linux | `whisper.cpp`, Parakeet/Cohere via `sherpa-onnx` (Metal/CUDA/Vulkan) | Yes: embedded/local `llama.cpp` + BYOK cloud | Partial: optional screenshot visual context for Assistant | Yes: dedicated Voice Assistant hotkey edits highlighted text | Yes: custom dictionary | [OpenWhispr/openwhispr](https://github.com/OpenWhispr/openwhispr) |
| **Hex (v2)** | Pure Rust + Rune UI + QuickJS/TS | MIT | macOS, Win, Linux | `transcribe.cpp` fork (Parakeet, Whisper; Metal/Vulkan) | Scriptable (`hex.config.ts` / OpenCode / external LLM); no built-in local normalizer | Scriptable per-app via `hex.config.ts` | No built-in inline Command Mode | Word replacements via config | [anomalyco/hex](https://github.com/anomalyco/hex) · [kitlangton/Hex](https://github.com/kitlangton/Hex) |
| **Voxtype** | Pure Rust daemon (no GUI) | MIT | Linux (Wayland/X11), macOS | Whisper, Parakeet TDT, Moonshine, Cohere (CPU/CUDA/Vulkan/ROCm) | External `stdin→stdout` pipe (`[output.post_process]` → Ollama/`llama.cpp`/script) | No | No | Per-user replacement tables + spoken punctuation | [peteonrails/voxtype](https://github.com/peteonrails/voxtype) · [voxtype.io](https://voxtype.io) |
| **Hyprwhspr** | Python + native bindings (ONNX/CTranslate2/PyTorch/`whisper.cpp`) | MIT | Linux only (Wayland + X11) | Parakeet TDT v3, Cohere Transcribe, Whisper, Qwen3-ASR | Optional hook to local OpenAI-compat LLM server / cloud | No | No (hotkey/CLI daemon) | `whisper_prompt` / `vocab.md` / word overrides | [goodroot/hyprwhspr](https://github.com/goodroot/hyprwhspr) · [hyprwhspr.com](https://hyprwhspr.com) |
| **nerd-dictation** | Python CLI script | GPL-3.0-or-later | Linux only (X11/Wayland) | VOSK-API only | No (user Python callback script only) | No | No | Manual regex/word replacement script | [ideasman42/nerd-dictation](https://github.com/ideasman42/nerd-dictation) |
| **Superwhisper** | Proprietary (Native Swift macOS; Win/iOS/Android) | Proprietary ($8.49/mo or $249.99 life; free local ASR) | macOS, Win (x64/ARM64), iOS, Android | Whisper, Parakeet (WhisperKit / ONNX), Cohere Transcribe | Yes: **S1-mini** (0.6B Qwen3 fine-tune, local GGUF) + cloud | **Strongest**: active app/URL auto-modes + field text, selection, clipboard (Super Mode) | Yes: Mode-driven transforms & deep links | Yes: custom vocabulary + text replacements | [superwhisper.com](https://superwhisper.com) · [s1-mini-GGUF](https://huggingface.co/superwhisper/s1-mini-GGUF) |
| **Spokenly** | Proprietary (native macOS/iOS + desktop/mobile) | Proprietary (free unlimited local; ~$10/mo cloud) | macOS, Win, Linux, iOS, Android | Whisper, Parakeet, Apple `SpeechAnalyzer` + cloud BYOK | Yes: Ollama, LM Studio, Apple Intelligence, or BYOK | Basic (surrounding text on mobile; modes on desktop) | Partial: Quick Commands, Modes, MCP server for coding agents | Yes: custom dict + word replacements | [spokenly.app](https://spokenly.app) |
| **MacWhisper** | Proprietary Native Swift | Proprietary (€64–65 one-time Pro) | macOS only | `whisper.cpp`, WhisperKit, Parakeet, Qwen-ASR | Post-transcription chat/summary via Ollama/LM Studio/BYOK | No (file-first desk; basic global floating dictation) | No | Basic prompt/replacement; no snippets | [macwhisper.com](https://macwhisper.com) |
| **Vibe** | Rust + Tauri | MIT | macOS, Win, Linux | Whisper, Parakeet TDT v3, Nemotron (CoreML/Vulkan) | Ollama / Claude post-transcription summary | No (file/stream transcriber, not cursor dictation) | No | No | [thewh1teagle/vibe](https://github.com/thewh1teagle/vibe) |

---

## 3. Project-by-Project Breakdown

### A. Open-Source Cross-Platform Desktop Apps

#### 1. Handy (`cjpais/Handy`)
- **Stack / License / Platforms**: Rust + Tauri v2 + React/TypeScript | **MIT** | macOS, Windows, Linux.
- **ASR & Local LLM**: Powered by author's own Rust crate [`cjpais/transcribe-rs`](https://github.com/cjpais/transcribe-rs) — local Whisper (`whisper.cpp` GPU) + Parakeet V3/Ultra (CPU ONNX) + Silero VAD. Optional post-processing routes *text only* to external Ollama, `llama.cpp` server, Apple Intelligence, or cloud APIs (OpenRouter/BYOK). No embedded/bundled local LLM.
- **Wispr Flow Hits**: Very fast local Parakeet latency, clean lightweight Tauri footprint, solid push-to-talk/toggle auto-paste, Custom Words bias list, CLI control flags (`--toggle-transcription`, `--toggle-post-process`).
- **Shortfalls**:
  - No automatic app-context awareness or per-app tone switching (tracked in community issues only).
  - No Command Mode / in-place rewrite of selected text.
  - LLM post-processing suffers from prompt-injection ambiguity (spoken questions can trigger assistant replies instead of cleaned transcripts) and requires users to run/configure an external LLM server.
  - Custom Words acts as a coarse hint layer prone to false-positive substitutions on short terms; no auto-learning or snippets.

#### 2. Whispering / Epicenter (`braden-w/whispering` → `EpicenterHQ/epicenter`)
- **Stack / License / Platforms**: Rust + Tauri + Svelte 5/SvelteKit + Dexie/IndexedDB | **AGPL-3.0-or-later** (originally MIT before folding into Epicenter monorepo) | macOS, Windows, Linux.
- **ASR & Local LLM**: Migrated from `whisper-rs` to `transcribe-rs` supporting local Whisper, Parakeet TDT 0.6B v3 (INT8 ONNX), and Moonshine alongside cloud APIs (Groq, OpenAI, Deepgram, ElevenLabs). Flexible **Transformations** pipeline sends raw transcripts to Ollama or cloud LLMs.
- **Wispr Flow Hits**: Multi-stage composable LLM transformation chains (good for custom cleanup/formatting), cross-platform auto-paste, local-first history DB, fast local Parakeet option.
- **Shortfalls**:
  - Copyleft AGPL-3.0 license (matters for commercial/derivative reuse).
  - Requires external Ollama or cloud keys for cleanup—no zero-setup embedded normalizer.
  - No automatic app/window/screen context capture, no in-place Command Mode on selected text, no auto-learning dictionary or snippet expansion.
  - UI feels more like a developer power-tool workbench than an invisible Wispr Flow pill.

#### 3. OpenWhispr (`OpenWhispr/openwhispr`)
- **Stack / License / Platforms**: **Electron** + React 19 + TypeScript + Tailwind v4 + `better-sqlite3` (FTS5) | **MIT** (with optional paid cloud sync) | macOS, Windows, Linux.
- **ASR & Local LLM**: Local `whisper.cpp` and `sherpa-onnx` (Parakeet, Cohere Transcribe) with Metal/CUDA/Vulkan; **local LLM inference via `llama.cpp`** plus cloud BYOK (OpenAI, Claude, Gemini, Groq, OpenRouter).
- **Wispr Flow Hits**: Closest open-source cross-platform feature match to Wispr Flow—includes a dedicated **Voice Assistant hotkey** (Command Mode that edits highlighted text in place), optional screenshot visual context, custom dictionary, and meeting transcription (Zoom/Teams/FaceTime).
- **Shortfalls**:
  - **Electron overhead**: heavy RAM/startup/bundle footprint compared to native Swift or Rust.
  - Chaining local `whisper.cpp` + general-purpose local `llama.cpp` adds noticeable latency and memory pressure vs. a tuned small normalizer.
  - Scope creep (meeting notes + notepad + cloud sync + dictation) dilutes raw dictation polish and latency focus; lacks Wispr Flow's automatic zero-config app/IDE syntax adaptation and auto-learning dictionary.

#### 4. Hex (`anomalyco/hex`, formerly `kitlangton/Hex`)
- **Stack / License / Platforms**: Rewritten from legacy macOS Swift/TCA into **pure Rust** + Anomaly's custom **Rune** UI framework + embedded QuickJS/TypeScript (`hex.config.ts`, `@kitlangton/hex` SDK) | **MIT** | macOS (Metal), Windows (WASAPI/Vulkan), Linux (X11/Wayland/Vulkan).
- **ASR & Local LLM**: Custom `transcribe.cpp` fork supporting Parakeet & Whisper locally. Post-processing via programmable TypeScript hooks (`hex.config.ts`) and optional external/OpenCode LLM integration—no bundled local cleanup model.
- **Wispr Flow Hits**: True native Rust cross-platform performance without Electron/WebView bloat, fast Parakeet/Whisper GPU acceleration, hackable per-app transforms via TS config.
- **Shortfalls**:
  - Developer-oriented scripting (`hex.config.ts`) instead of out-of-the-box zero-config self-correction, app-context tone adaptation, Command Mode, or auto-learning dictionary.
  - Young cross-platform rewrite (custom Rune UI ecosystem).

---

### B. Open-Source Native & Linux-First Tools

#### 5. VoiceInk (`Beingpax/VoiceInk`, [tryvoiceink.com](https://tryvoiceink.com))
- **Stack / License / Platforms**: Native **Swift** (macOS 14.4+, Apple Neural Engine, Vision framework, Accessibility APIs) | **GPL-3.0** (free to compile from source; notarized binary + auto-updates sold one-time $25–$49) | **macOS only**.
- **ASR & Local LLM**: Local `whisper.cpp`, Parakeet (FluidAudio), `TranscribeCpp` (GGUF). Local LLM cleanup via **VoiceInk Refine** (on-device model, ~16GB Apple Silicon recommended), Ollama, or BYOK.
- **Wispr Flow Hits**: Strongest open-source implementation of Wispr Flow's smart UX—auto-switching **Modes** by active app or browser URL, immediate workspace context capture (selected text via Accessibility, clipboard, active window OCR via Apple Vision), personal dictionary with auto-learning & text replacements, *Rewrite* & *Assistant* modes.
- **Shortfalls**:
  - **macOS-only** (deep Swift/Vision/CoreML lock-in; zero Linux or Windows support).
  - Prebuilt notarized binaries are paid; GPL-3.0 copyleft.
  - Local Refine requires relatively heavy Apple Silicon RAM; Mode switching still feels more explicit than Wispr Flow's invisible unified flow.

#### 6. Voxtype (`peteonrails/voxtype`, [voxtype.io](https://voxtype.io))
- **Stack / License / Platforms**: **Pure Rust single binary daemon** (no GUI; Waybar/notification integration, `wtype`/`dotool` injection) | **MIT** | Linux (Wayland/X11) + macOS (Homebrew).
- **ASR & Local LLM**: Local Whisper, Parakeet TDT, Moonshine, Cohere across CPU (AVX2/AVX512), CUDA, Vulkan, ROCm/MIGraphX. Optional Unix-style `stdin → stdout` post-processing pipe (`[output.post_process]`) to Ollama, `llama.cpp`, or shell scripts, with timeout/error fallback to raw text.
- **Wispr Flow Hits**: Ultra-lean Rust binary (no Python venv/Electron), fast multi-engine local ASR, clean replacement tables, spoken punctuation, graceful post-process fallback.
- **Shortfalls**:
  - CLI/daemon-only (no onboarding UI, floating waveform, history UI, or Windows support).
  - No embedded local LLM (relies on shelling out), no app/window/screen context, no Command Mode, no live streaming LLM cleanup (batch-only).

#### 7. Hyprwhspr (`goodroot/hyprwhspr`, [hyprwhspr.com](https://hyprwhspr.com))
- **Stack / License / Platforms**: **Python** orchestrator + native bindings (ONNX Runtime, CTranslate2, PyTorch, `whisper.cpp`) + `wl-clipboard`/`wtype` | **MIT** | **Linux only** (Wayland compositors like Hyprland/Sway/Niri + X11).
- **ASR & Local LLM**: Broad local model matrix—Parakeet TDT v3 (`onnx-asr`), Cohere Transcribe, Whisper, Qwen3-ASR (strong CJK), with GPU VRAM unloading. Optional post-processing hooks to local OpenAI-compatible servers or cloud LLMs.
- **Wispr Flow Hits**: Best-in-class Linux/Wayland compositor integration, VRAM management, wide local ASR choice (including CJK via Qwen3-ASR), `vocab.md` / `whisper_prompt` steering.
- **Shortfalls**:
  - Linux-only and Python-based (heavier dependency/runtime management than Rust).
  - No native app-context tone/code adaptation, no Command Mode, no polished cross-platform UI or embedded cleanup LLM.

#### 8. nerd-dictation (`ideasman42/nerd-dictation`)
- **Stack / License / Platforms**: Lightweight hackable **Python** script + `xdotool`/`ydotool`/`wtype` | **GPL-3.0-or-later** | **Linux only**.
- **ASR & Local LLM**: **VOSK-API** only. No LLM post-processing (only user-written Python string-replacement callbacks).
- **Wispr Flow Hits**: Zero-cloud streaming dictation, minimal RAM with small VOSK models, scriptable hotkey start/stop (`begin`/`end`).
- **Shortfalls**: Legacy-era accuracy—lowercase, unpunctuated output by default, single-language models, high WER on jargon/homophones, no self-correction, no LLM cleanup, no context awareness, no Command Mode, no UI.

---

### C. Proprietary Local-First Benchmarks (Context & UX Bar)

#### 9. Superwhisper ([superwhisper.com](https://superwhisper.com))
- **Stack / License / Platforms**: Proprietary (native Swift on macOS; native Windows x64/ARM64, iOS, Android) | Free local ASR tier; Pro $8.49/mo or $249.99 lifetime.
- **ASR & Local LLM**: Local Whisper, Parakeet (WhisperKit on macOS / ONNX on Windows), Cohere Transcribe. **Major 2025–2026 milestone**: released open-weights **`superwhisper/s1-mini`** ([HuggingFace GGUF](https://huggingface.co/superwhisper/s1-mini-GGUF)) — a 0.6B-parameter text normalizer fine-tuned from Qwen3-0.6B (~462 MB `Q4_K_M`, Apache 2.0 + naming clause `"S1-mini" by "Superwhisper"`) specifically trained to strip fillers, resolve self-corrections, and format dates/numbers/emails locally with sub-second latency.
- **Wispr Flow Hits vs. Shortfalls**: Matches or beats Wispr Flow on local privacy and deep **Super Mode** context (active app + text field + selection + 3s clipboard). Shortfalls: closed-source, expensive ($249.99), no Linux support, and Mode management has more cognitive overhead than Wispr Flow's invisible auto-formatting.

#### 10. Spokenly ([spokenly.app](https://spokenly.app))
- **Stack / License / Platforms**: Proprietary closed-source | Free unlimited local ASR + BYOK; ~$10/mo managed cloud | macOS, Windows, Linux, iOS, Android.
- **ASR & Local LLM**: Local Whisper, Parakeet, Apple `SpeechAnalyzer`; local LLM cleanup via Ollama, LM Studio, or Apple Intelligence; unique **MCP server** for Claude Code/Cursor/Codex voice input; strict local-only network-blocking toggle.
- **Wispr Flow Hits vs. Shortfalls**: Strong cross-platform reach, developer MCP hook, zero-cost local ASR. Shortfalls: closed-source, relies on external Ollama/LM Studio or cloud for LLM cleanup (no bundled fast normalizer), weaker desktop app-context scraping than Superwhisper/Wispr Flow.

#### 11. MacWhisper ([macwhisper.com](https://macwhisper.com))
- **Stack / License / Platforms**: Proprietary Native Swift | Free basic; €64–65 lifetime Pro | **macOS only**.
- **ASR & Local LLM**: `whisper.cpp`, WhisperKit, Parakeet, Qwen-ASR; post-transcription summaries/chat via Ollama/LM Studio/BYOK.
- **Wispr Flow Hits vs. Shortfalls**: Gold standard for local *file/meeting transcription*, not real-time dictation. Its Pro "Global" dictation overlay lacks self-correction cleanup pipeline, app-context adaptation, Command Mode, and snippets; sequential WhisperKit → Ollama handoff adds lag on base Apple Silicon.

---

### D. Notable 2025–2026 Rust & Local-AI Ecosystem Projects / Building Blocks

- **Vibe ([thewh1teagle/vibe](https://github.com/thewh1teagle/vibe))**: Rust + Tauri, MIT, cross-platform. Supports Whisper, Parakeet TDT v3, Nemotron (CoreML/Vulkan) + Ollama summaries. Open-source peer to MacWhisper (file/stream transcription, diarization, subtitles), **not** a cursor-injection dictation replacement for Wispr Flow.
- **Handy / Rust Tauri Derivatives**: **SpeakoFlow** ([AbhishekBarali/SpeakoFlow](https://github.com/AbhishekBarali/SpeakoFlow), MIT), **WhimprFlow** ([Blueturboguy07/WhimprFlow](https://github.com/Blueturboguy07/WhimprFlow), MIT, bundles `whisper-rs` + `llama.cpp` worker), and **dicta** ([nitintf/dicta](https://github.com/nitintf/dicta), MIT, ~10 MB macOS Tauri/Metal menu-bar app). Mostly early/single-author forks filling specific gaps (e.g., `llama.cpp` cleanup or analytics) without broad stability or full context/command engines.
- **Key Open Building Blocks**:
  - [`cjpais/transcribe-rs`](https://github.com/cjpais/transcribe-rs): De-facto Rust ASR abstraction unifying `whisper.cpp` (Metal/CUDA/Vulkan) + ONNX (`ort`) for Parakeet, Moonshine, and Canary.
  - [`superwhisper/s1-mini-GGUF`](https://huggingface.co/superwhisper/s1-mini-GGUF): Open-weights 0.6B GGUF dictation normalizer (Apache 2.0 + attribution clause) proving that embedded sub-500 MB `llama.cpp` cleanup can replace general-purpose Ollama setups.

---

## 4. The Clear Remaining Gap for a Fast, Open-Source Rust + Local-AI Wispr Flow Alternative

Every existing tool hits at most 3–4 of Wispr Flow's 6 pillars. Specifically, the market splits cleanly along three unresolved fault lines:
- **Fast native Rust/Wayland tools** (`Handy`, `Hex`, `Voxtype`) solve **low-latency local ASR** (`Parakeet`/`Whisper`), but punt on **embedded LLM cleanup, app-context awareness, Command Mode, and UX polish**.
- **Feature-rich macOS native apps** (`VoiceInk`, `Superwhisper`) prove **local ASR + context awareness + cleanup** works great, but are **macOS-only** (VoiceInk) or **closed-source/paid** (Superwhisper, Spokenly).
- **Cross-platform feature-complete OSS** (`OpenWhispr`, `Whispering`) either carry **Electron weight** (`OpenWhispr`), **AGPL licensing + no context/command engine** (`Whispering`), or force users to manage **external Ollama servers**.

### Six Concrete Gaps an Open-Source Rust + Local-AI Tool Can Own

1. **Zero-Config Embedded Micro-LLM Normalizer (Not "BYO Ollama")**
   - Almost every OSS tool (`Handy`, `Whispering`, `Voxtype`, `Hyprwhspr`, `Hex`) pushes LLM cleanup to an external Ollama/OpenAI server, adding setup friction, multi-second latency, and prompt-injection bugs (where dictating a question makes the LLM *answer* it).
   - **Opportunity**: Embed `llama.cpp` (or Candle/MLX) directly in Rust with a dedicated, non-conversational ~0.5B–1.5B GGUF normalizer (e.g., `S1-mini` / fine-tuned Qwen3-0.6B/1.7B) kept warm in memory alongside `Parakeet TDT v3` via `transcribe-rs`. Target **<500–800 ms total post-release latency** for filler stripping + mid-sentence self-correction + punctuation with zero prompt-injection drift.

2. **Cross-Platform Automatic App & Code Context Awareness (Without Manual Modes)**
   - Only `VoiceInk` (macOS-only) and `Superwhisper` (closed-source) read active app + selected text + clipboard/window context. On Linux (Wayland/X11) and Windows, *no* open-source Rust tool natively adapts tone/formatting to Slack vs. Mail vs. VS Code/Cursor/terminal (identifiers, camelCase, file paths) automatically without forcing users to manually configure or switch Modes.
   - **Opportunity**: Native OS context adapters in Rust (macOS Accessibility API, Windows UI Automation, Linux AT-SPI / Wayland compositor IPC + X11 window properties) with strict password/sensitive-field exclusion.

3. **First-Class Inline Command Mode (Selection → Spoken Edit → Diff/Replace)**
   - Among OSS tools, only `OpenWhispr` (Electron) has a dedicated voice-edit hotkey for highlighted text; `Handy`, `Hex`, `Voxtype`, `Whispering`, and `Hyprwhspr` all lack native Command Mode.
   - **Opportunity**: Separate lightweight hotkey that grabs highlighted text via Accessibility/clipboard, routes `(selection + spoken instruction)` to a local 1.5B–4B instruction model (or optional BYOK fallback), and replaces text atomically with instant undo.

4. **Auto-Learning Personal Dictionary & Voice Snippets (Injected Across Both ASR & Normalizer)**
   - Current OSS dictionaries are static hint lists (`Handy` Custom Words, `Voxtype` static regex tables) that cause false positives or fail when ASR phonetically mangles novel terms.
   - **Opportunity**: Observe post-paste manual user edits (or 1-click correction capture) to auto-populate a local dictionary, and feed terms into *both* ASR biasing (`initial_prompt`/hotwords) *and* the embedded local LLM normalizer's constrained prompt—plus deterministic voice-triggered snippet expansion.

5. **Native Cross-Platform Polish Without Electron (MIT/Apache Permissive)**
   - `OpenWhispr` uses Electron; `VoiceInk` is macOS-only GPL-3.0; `Whispering` is AGPL-3.0; `Voxtype` has no GUI; `Hex` is still script-driven.
   - **Opportunity**: Permissively licensed (MIT/Apache-2.0) Rust core + tiny native or lightweight Tauri/GPUI floating pill overlay (live audio waveform, instant undo/retry, history, one-click model manager) shipping natively for macOS, Windows, and Linux (first-class Wayland + X11).

6. **Streaming / Speculative Overlap to Hide Dual-Model Latency**
   - Running ASR + local LLM sequentially (`Audio → Whisper → Ollama`) is the #1 complaint in `MacWhisper`/`Handy`/`Voxtype` workflows.
   - **Opportunity**: Overlap VAD-chunked incremental ASR (Parakeet/Moonshine streaming) *while the user is still speaking*, so on key release only the final tail chunk + sub-200 ms micro-LLM normalization pass remains—beating cloud Wispr Flow's ~1.5–2 s round-trip entirely offline.
