# Local Smart Dictation Architecture: Replicating Wispr Flow 100% On-Device

Below is a dense, implementation-oriented technical blueprint for replicating Wispr Flow’s five core “smart dictation” UX capabilities entirely locally (optimized for macOS / Apple Silicon, with cross-platform notes), backed by primary sources.

---

## End-to-End Local Pipeline Overview

```text
[Audio]
  └─► (1) ASR Layer + Local Biasing (Parakeet TDT + CTC Spotter / sherpa-onnx / Whisper / Apple SpeechAnalyzer)
        └─► Raw Transcript
              └─► (2) Fast Deterministic Pre-Pass (<2ms)
                    ├─ Standalone Snippet Check (Aho-Corasick) ──► Instant Paste (bypass LLM)
                    ├─ Inline Snippet Sentinel Substitution («SNIP_0»)
                    ├─ Context Snapshot (App BundleID + Browser AXURL + AXRole + Active Repo/Symbols + Selection)
                    └─ Phonetic Pre-Retrieval (Double Metaphone + SymSpell/Jaro-Winkler → top-K ≤ 12 terms)
                          └─► (3) Tiny Local LLM (0.5B–3B, KV-Cached Static System Prompt)
                                ├─ Mode Router: Dictation Cleanup vs. Command Mode (Selected Text Edit)
                                ├─ Dynamic User Header: STYLE + VOCAB (≤12 terms) + CODE_SYMBOLS
                                └─ Raw Text / <selected> + <instruction>
                                      └─► (4) Deterministic Post-Pass (<1ms)
                                            ├─ Re-hydrate «SNIP_N» payloads ({{date}}, {{clipboard}})
                                            ├─ App-Specific Deterministic Rules (strip trailing `.` in Search/Chat/Terminal)
                                            └─ Inject via AXSelectedText or Transient-Tagged NSPasteboard + Cmd+V
```

---

## 1. Personal Dictionary & Custom Vocabulary (Both Layers)

Relying solely on an LLM fails when ASR mangles an OOV term beyond recognition; relying solely on ASR biasing degrades accuracy when dictionaries grow past a few hundred entries. Best practice is **dual-layer biasing**: lightweight ASR-layer biasing for high-priority/active terms + phonetic pre-retrieval RAG for the full personal dictionary at the LLM layer.

### 1A. ASR-Layer Biasing by Engine

| Engine / Runtime | Biasing Mechanism | Hard Limits & Gotchas | Primary Sources |
|---|---|---|---|
| **Whisper (`whisper.cpp` / `WhisperKit`)** | `initial_prompt` (`--prompt` in `whisper.cpp`, `DecodingOptions.promptTokens` in `WhisperKit`) | **224-token ceiling** (half of `n_text_ctx = 448`). Overflow silently drops the *beginning* and keeps only the **final 224 tokens**. Whisper is **not instruction-following**—pack priority terms into natural prose sentences at the tail rather than comma lists. For strict command grammars, `whisper.cpp` supports GBNF grammar masks. | [OpenAI Whisper Prompting Guide](https://platform.openai.com/docs/guides/speech-to-text/prompting), [`ggml-org/whisper.cpp`](https://github.com/ggml-org/whisper.cpp), [`argmaxinc/WhisperKit`](https://github.com/argmaxinc/WhisperKit) |
| **Parakeet CoreML (`FluidAudio` on Apple Silicon)** | **Dual-Encoder CTC Keyword Spotting + `VocabularyRescorer`**: runs Parakeet TDT for primary transcription alongside a frame-synchronous (~40ms) companion CTC encoder (`parakeet-ctc-110m-coreml`). | Supports canonical terms + explicit phonetic `aliases` (e.g., `"Haagen-Dazs"` ← `["Hagen-Dazs", "Hagen Das"]`). Tuned anti-over-substitution defaults: `defaultMinSpotterScore: -15.0`, `defaultMinVocabCtcScore: -12.0`, `defaultCbw: 3.0`, `defaultMinSimilarity: 0.52`. Best in batch mode (`AsrManager`), not live EOU streaming. | [`FluidInference/FluidAudio`](https://github.com/FluidInference/FluidAudio), [`FluidInference/parakeet-ctc-110m-coreml`](https://huggingface.co/FluidInference/parakeet-ctc-110m-coreml) |
| **NVIDIA NeMo (Parakeet TDT / CTC / Canary)** | **GPU-PB / TurboBias** (`NGPU-LM` shallow fusion via GPU-accelerated phrase-boosting tree). | Works at decode time with zero retraining across CTC, RNN-T/TDT, and AED, scaling to thousands of phrases. **Critical Parakeet-TDT rule**: Parakeet outputs true-cased text with punctuation, so `key_phrases_file` entries **must be properly capitalized** (and acronyms ALL-CAPS) to match BPE tokenization. | [TurboBias Paper (`arXiv:2508.07014`)](https://arxiv.org/abs/2508.07014), [NVIDIA NeMo ASR Docs](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/intro.html), [`NVIDIA-NeMo/NeMo`](https://github.com/NVIDIA-NeMo/NeMo) |
| **`sherpa-onnx` (Transducers / Zipformer)** | Aho-Corasick hotword boosting integrated into **`modified_beam_search`**. | Requires `--decoding-method=modified_beam_search` (ignored under `greedy_search`), `--hotwords-file` (`TERM :2.5` with score strictly at EOL), `--hotwords-score`, `--modeling-unit=bpe`, `--bpe-vocab`. **Caveat**: NeMo TDT/Parakeet paths in `sherpa-onnx` have historically defaulted to greedy decoding; `modified_beam_search` on TDT can be experimental/repetition-prone. | [sherpa-onnx Hotwords Docs](https://k2-fsa.github.io/sherpa/onnx/hotwords/index.html), [`k2-fsa/sherpa-onnx`](https://github.com/k2-fsa/sherpa-onnx) |
| **Moonshine (`moonshine-ai/moonshine`)** | `set_keyterms([...])` and `set_context("reference passage...")` (auto-extracts domain terms). | Keep lists curated (tens to low hundreds); thousands of terms degrade accuracy. Primarily targeted at streaming architectures. | [`moonshine-ai/moonshine`](https://github.com/moonshine-ai/moonshine) |
| **Apple Speech (macOS Native)** | **Modern**: `SpeechAnalyzer` + `DictationTranscriber` + `AnalysisContext.contextualStrings[.general]` + `lmConfiguration`. **Deep LM**: `SFCustomLanguageModelData` (macOS 14+, `PhraseCount` + templates). **Legacy**: `SFSpeechAudioBufferRecognitionRequest.contextualStrings`. | Keep `contextualStrings` to ≤ ~100 short (1–2 word) phrases. Note: `DictationTranscriber` supports inline `AnalysisContext.contextualStrings`; long-form `SpeechTranscriber` historically differs. | [`SpeechAnalyzer`](https://developer.apple.com/documentation/speech/speechanalyzer), [`DictationTranscriber`](https://developer.apple.com/documentation/speech/dictationtranscriber), [`SFCustomLanguageModelData`](https://developer.apple.com/documentation/speech/sfcustomlanguagemodeldata) |

### 1B. Post-Processing LLM Layer: Phonetic RAG Pre-Retrieval

Semantic vector embeddings fail for ASR error correction because errors are **acoustic, not semantic** (e.g., `"Thompson"` vs. `"Thomson"`, `"Kube control"` vs. `"kubectl"`, `"Whisper"` vs. `"Wispr"`). Dumping a 2,000-word dictionary into a 1.5B–3B local LLM wastes prefill latency and causes **contextual hallucination** (the LLM forces unrelated dictionary terms into normal prose).

**Primary Research Basis:**
* *Contextualization of ASR with LLM using phonetic retrieval-based augmentation* ([`arXiv:2409.15353`](https://arxiv.org/abs/2409.15353)) — 3-stage pipeline: span detection → G2P/phoneme normalized edit-distance retrieval → context-aware LLM generation.
* *LLM-based Generative Error Correction for Rare Words with Synthetic Data and Phonetic Context* ([`arXiv:2505.17410`](https://arxiv.org/abs/2505.17410)) — grounding LLM GER with phonetic candidates eliminates rare-word hallucination.
* *Contextual Biasing for ASR in Speech LLM with Common Word Cues* ([`arXiv:2604.12398`](https://arxiv.org/abs/2604.12398)).

**Concrete Sub-Millisecond Local Pre-Retrieval Algorithm (Rust / Swift):**
1. **Index Time (SQLite / In-Memory Index on Dictionary Mutation):**
   For each dictionary entry `(canonical, aliases[], category, boost_weight)`:
   * Store **Double Metaphone** primary + secondary codes (handles English + European/Slavic/Romance surnames far better than Soundex; e.g., `Smith`/`Smyth`).
   * For multi-word or compound terms (`PostgreSQL`, `kubectl`, `camelCase`), index **both** the whole token and de-compounded spoken tokens (`"post gres q l"`, `"kube control"`, `"camel case"`).
   * Optionally store **CMUdict** ([CMU Pronouncing Dictionary](http://www.speech.cs.cmu.edu/cgi-bin/cmudict)) ARPAbet phoneme strings (or tiny local G2P rules) for exact phoneme Levenshtein distance.
   * Build a **SymSpell** symmetric-delete index (edit distance ≤ 2) over phonetic codes and surface aliases for O(1) fuzzy lookup.
2. **Query Time (<1ms per utterance):**
   * Tokenize raw ASR transcript into sliding **1-, 2-, and 3-gram windows** (stripped of punctuation, excluding stopwords).
   * Query Double Metaphone buckets + SymSpell delete-index for every n-gram.
   * Rerank candidates with a hybrid score:
     $$\text{score} = 0.6 \cdot (1 - \text{NormPhonemeEditDist}) + 0.3 \cdot \text{JaroWinkler} + 0.1 \cdot \text{Recency/ContextBoost}$$
   * Keep only **top-$K$ ($K \le 12$, threshold $\ge 0.65$)** unique terms.
3. **Compact Prompt Injection (Preserving KV Cache):**
   * Never inject dynamic vocabulary into the system prompt (breaks prefix caching). Append a tiny compact line in the user turn:
     ```text
     VOCAB: Wispr Flow, kubectl, PostgreSQL, Alex Rivera
     RAW: i used whisper flow to run kube control on postgres
     ```
4. **Automatic Learning Loop (Wispr Flow Parity):**
   * After pasting text, watch the focused `AXUIElement` (`kAXValueAttribute` / `kAXSelectedTextRangeAttribute`) for ~8–10 seconds (or until focus changes).
   * Diff the inserted span against the user's manual edits. If a single 1–2 word span changed with high phonetic similarity (`DoubleMetaphone` match or Jaro-Winkler ≥ 0.65), prompt or auto-record `(canonical: user_edit, alias: asr_raw)` into the local dictionary.

---

## 2. Developer & Code-Aware Dictation (100% Local, Zero Leakage)

Replicating Wispr Flow’s Code Mode locally requires solving three problems without IDE plugins or cloud calls: **(a) finding the active repo/file, (b) extracting & phonetically indexing symbols, and (c) formatting identifiers/CLI syntax.**

### 2A. Discovering Active File, Repo Root & Shell CWD on macOS

1. **Frontmost App Identification:**
   `NSWorkspace.shared.frontmostApplication` → `bundleIdentifier` + `processIdentifier` (`pid`).
2. **Waking Lazy Accessibility Trees (Electron / Chromium):**
   VS Code, Cursor, Windsurf, Slack, and Chrome lazy-load their AX trees unless assistive tech is active. Before querying, set both flags on the app's `AXUIElement`:
   ```swift
   let axApp = AXUIElementCreateApplication(pid)
   AXUIElementSetAttributeValue(axApp, "AXManualAccessibility" as CFString, true as CFTypeRef)
   AXUIElementSetAttributeValue(axApp, "AXEnhancedUserInterface" as CFString, true as CFTypeRef)
   ```
   *(Primary sources: [Electron Accessibility Docs](https://www.electronjs.org/docs/latest/tutorial/accessibility), [Chromium AX design](https://www.chromium.org/developers/design-documents/accessibility/)).*
3. **Active File Discovery (Tiered Strategy):**
   * **Native macOS Editors (Xcode, BBEdit, Nova, TextEdit):** Query `kAXDocumentAttribute` (`accessibilityDocument`) on the focused window → returns exact `file://` URL directly ([Apple `NSAccessibility.Attribute.document`](https://developer.apple.com/documentation/appkit/nsaccessibility/attribute/document)).
   * **Electron Editors (VS Code / Cursor) & Zed:** Read `kAXTitleAttribute` on the focused window (e.g., `AudioEngine.swift — owo-speak`), and resolve the workspace root by reading VS Code's local `storage.json` / `state.vscdb` recently-opened workspaces or inspecting open file descriptors via `proc_pidinfo(pid, PROC_PIDLISTOPENFILES, ...)`.
   * **Terminals (Ghostty, iTerm2, Alacritty, Kitty, Terminal.app, Warp):** Walk child processes of the terminal PID (or active PTY foreground process group) and call Darwin `libproc`'s `proc_pidinfo(child_pid, PROC_PIDVNODEPATHINFO, 0, &vpi, sizeof(vpi))` to read `vpi.pvi_cdir.vip_path` (exact active shell CWD). Wrap in a tiny C helper rather than hand-aligning XNU structs in Swift/Rust.
   * **Git Root:** Walk upward from the resolved file/CWD until `.git` is found.

### 2B. Fast Local Symbol & File Indexing

* **File Tree:** Run `git ls-files` (or Rust `ignore` crate respecting `.gitignore`), cached per repo root and invalidated on `.git/index` mtime or FSEvents.
* **Symbol Extraction (Zero Cloud, <20ms incremental):**
  * Parse the **active open file** + **recently modified files** (`git diff --name-only` / `git status --porcelain`) using **Tree-sitter** (or lightweight regex for `fn`/`func`/`def`/`class`/`struct`/`interface`/`const`/`type` declarations) plus manifest dependencies (`package.json`, `Cargo.toml`, `Package.swift`, `pyproject.toml`).
  * Priority ranking for biasing budget: **(1) Active file symbols** > **(2) Caret surrounding ±300 chars via `kAXValueAttribute`/`kAXSelectedTextRangeAttribute`** > **(3) Modified repo files** > **(4) All repo filenames** > **(5) Dependencies**.
* **De-Compounding Identifiers for Phonetic Matching (The Key Trick):**
  Users do not say `"pending underscore withdrawal underscore amount"`—they say *"check pending withdrawal amount"*.
  * Split every indexed symbol on camelCase/snake_case/kebab-case/path boundaries:
    * `pendingWithdrawalAmount` → spoken key `"pending withdrawal amount"`
    * `proc_pidinfo` → spoken key `"proc pid info"`
    * `src/audio/vad_stream.rs` → spoken keys `"vad stream"`, `"vad stream dot rs"`
  * Index those spoken keys in the **same phonetic pre-retrieval index** from Section 1B! When the raw transcript mentions *"pending withdrawal amount"* or *"vad stream"*, pre-retrieval injects `CODE_SYMBOLS: pendingWithdrawalAmount, src/audio/vad_stream.rs` into the LLM prompt.

### 2C. Hybrid Formatting: Explicit Voice Formatters + Language-Aware LLM Rules

Borrowing from **Talon Voice** ([Talon Wiki](https://talon.wiki/)) and **Superwhisper** ([Superwhisper Modes](https://superwhisper.com/)):
* **Deterministic Prefix Formatters (optional power-user pass before/after LLM):**
  * `"camel <words>"` → `camelCase`, `"snake <words>"` → `snake_case`, `"pascal <words>"` → `PascalCase`, `"kebab <words>"` → `kebab-case`, `"flag <word>"` → `--word`, `"short flag <letter>"` → `-l`.
* **Automatic Language Casing Hint:** Derive active language from file extension (`.py`/`.rs` → prefer `snake_case`; `.ts`/`.js`/`.swift` → prefer `camelCase`; Terminal → preserve `--cli-flags`, never convert `--` into em-dash `—`, never auto-capitalize commands like `git`, `rg`, `cargo`, `kubectl`).
* **Local Screen Context (Optional Fallback):** As implemented in [`Beingpax/VoiceInk`](https://github.com/Beingpax/VoiceInk), if `AXValue` is unavailable (e.g., remote SSH/tmux), optionally grab active window text via Apple's on-device `Vision` (`VNRecognizeTextRequest`) strictly as a user-opt-in local fallback.

---

## 3. Deterministic Voice Snippets & Shortcut Expansion

### 3A. Matching Algorithm
* Use a compiled **Aho-Corasick** automaton (Rust `aho-corasick` crate with `MatchKind::LeftmostLongest` or `daachorse` double-array Trie; Swift compiled word-level Trie) built over normalized trigger phrases (lowercased, punctuation stripped).
* Enforce **word boundaries** before and after matches so trigger `"cal"` never fires inside `"calculate"`.
* Rebuild the automaton in <1ms whenever the user adds/edits snippets.

### 3B. Critical Ordering Trap: Pre-LLM vs. Post-LLM

| Naive Approach | Failure Mode |
|---|---|
| Expand **before** LLM only | Tiny LLM “cleans up,” summarizes, or corrupts URLs, code blocks, emails, or signature line breaks. |
| Expand **after** LLM only | LLM rewrites the trigger phrase (*“drop my cal link”* → *“share my calendar link”*), causing exact match to miss. |

**Solution — Two-Phase Sentinel Expansion:**
1. **Standalone Fast-Path (Pre-LLM):** Normalize the entire raw ASR transcript (trim whitespace, strip trailing punctuation/filler like `"uh"`). If the entire utterance equals a snippet trigger → **skip the LLM completely** and paste the expanded snippet in <5ms.
2. **Inline Sentinel Pass (Pre-LLM):** Run Aho-Corasick on raw ASR text. Replace every matched trigger span with a collision-free sentinel token (`«SNIP_0»`, `«SNIP_1»`).
   * *Tip for Whisper/Parakeet punctuation drift:* Tokenize the raw transcript into words while keeping original character offsets; match Aho-Corasick on the normalized word stream so `"My calendar, link."` still matches trigger `"my calendar link"`.
3. **LLM Pass:** Include a 1-line invariant rule in the cached system prompt: `Preserve «SNIP_N» tokens verbatim.`
4. **Post-LLM Hydration (<1ms):** Deterministically replace `«SNIP_N»` with the exact payload, resolving local template variables (`{{date}}`, `{{iso_date}}`, `{{clipboard}}`, `{{selection}}`).

---

## 4. Command Mode (Transform Selected Text vs. Normal Dictation)

### 4A. Bulletproof Selected-Text Capture on macOS

1. **Primary Path (Zero Clipboard Side Effects):**
   * Wake Electron AX (`AXManualAccessibility = true`), get `kAXFocusedUIElementAttribute`, read `kAXSelectedTextAttribute`.
   * Verify `selectedText` is non-empty and trimmed length > 0.
2. **Fallback Path (For Webviews / Electron / Custom Canvas Apps where `AXSelectedText` fails):**
   * Snapshot **all** pasteboard item types/data (`NSPasteboard.general.pasteboardItems`) and record `let beforeCount = pb.changeCount`.
   * Post synthetic `Cmd+C` via `CGEvent` (`kCGHIDEventTap`).
   * Poll `pb.changeCount` every 5ms up to **100ms**.
   * If `changeCount` incremented → read `pb.string(forType: .string)` as `selectedText`, then immediately restore the snapshotted items with **`org.nspasteboard.TransientType`** and **`org.nspasteboard.AutoGeneratedType`** markers ([nspasteboard.org](http://nspasteboard.org/)) so clipboard managers (Raycast, Maccy, Alfred, Paste) ignore the temporary hop.
   * If `changeCount` did **not** increment → no selection exists; proceed in normal dictation mode.

### 4B. Routing: Command Mode vs. Normal Replacement

When text is highlighted and the user speaks, there is a genuine ambiguity: *"make this punchier"* is a **command**, whereas *"see you at 3pm"* is a **replacement** for the highlighted text.

* **Tier 1 (Zero-Ambiguity UX — Recommended Primary):** Separate trigger (e.g., `Fn` = Dictate, `Fn+Cmd` or `Option+Space` = Command Mode), matching Wispr Flow Pro and Superwhisper.
* **Tier 2 (Auto-Routing When Text Is Selected on Single Hotkey):**
  1. **Fast Deterministic Gate (<1ms):** Route to Command Mode if the utterance matches an imperative/meta-edit lead-in (`^(make (this|it)|turn (this|it) into|rewrite|rephrase|shorten|expand|fix|summarize|translate|convert|bullet|format|reply|explain|clean up|change tone)\b`) AND length is ≤ 25 words.
  2. **Unified LLM Fallback (for ambiguous selections):** Pass both `<selected>` and `<utterance>` with an explicit 2-branch instruction or lightweight JSON/tag prefix (`{"mode":"edit"|"replace","text":"..."}`) so the 1.5B–3B model decides whether the speech is an instruction about `<selected>` or replacement dictation.

### 4C. Edit-in-Place Prompting & Safe Text Injection

* **Anti-Chatter Prompt Framing (Crucial for 0.5B–3B Models):**
  ```text
  Transform <selected> according to <instruction>.
  Rules: Output ONLY the final transformed text. Never add preamble, quotes, explanations, or markdown fences unless asked. Preserve original meaning and formatting unless instructed otherwise.
  ```
* **Injection Hierarchy:**
  1. Try `AXUIElementSetAttributeValue(focusedElement, kAXSelectedTextAttribute, output as CFTypeRef)` if `AXUIElementIsAttributeSettable` is true (instant, preserves clipboard).
  2. Fallback: snapshot clipboard → write `output` tagged with `org.nspasteboard.TransientType` + `org.nspasteboard.AutoGeneratedType` → post synthetic `Cmd+V` → **wait ~150–200ms** before restoring original clipboard (Electron/Chromium reads the pasteboard asynchronously after receiving `Cmd+V`; restoring too fast pastes the old clipboard!).

---

## 5. Per-App Style & Tone Profiles (Fast Local Rules + Tiny Prompt Headers)

### 5A. Local Context Classification (<5ms, Zero AppleScript Prompts)

Combine three macOS signals in priority order:
1. **App Bundle ID:** `NSWorkspace.shared.frontmostApplication?.bundleIdentifier`
   * Chat: `com.tinyspeck.slackmacgap`, `com.apple.MobileSMS`, `com.hnc.Discord`, `ru.keepcoder.Telegram`
   * Email: `com.apple.mail`, `com.microsoft.Outlook`, `com.readdle.smartemail-Mac`, `com.superhuman.electron`
   * IDE/Code: `com.microsoft.VSCode`, `com.todesktop.230313mzl4w4u92` (Cursor), `dev.zed.Zed`, `com.apple.dt.Xcode`
   * Terminal: `com.mitchellh.ghostty`, `com.googlecode.iterm2`, `com.apple.Terminal`, `net.kovidgoyal.kitty`, `dev.warp.Warp-Stable`
   * Notes/Docs: `md.obsidian`, `notion.id`, `com.apple.Notes`, `com.linear`
2. **Active Browser URL via Accessibility (No AppleScript Permission Dialog):**
   For Safari, Chrome, Arc, Brave, Edge: traverse focused window's AX tree for `kAXRoleAttribute == "AXWebArea"` and read `kAXURLAttribute` (fallback: `AXTextField`/`AXComboBox` with role description containing `"address"`/`"url"`). Route web apps by hostname:
   * `mail.google.com` / `outlook.live.com` → **Email**
   * `app.slack.com` / `discord.com` → **Chat**
   * `github.com` / `gitlab.com` → **Code / PR**
   * `chatgpt.com` / `claude.ai` → **AI Prompt**
   * `docs.google.com` / `notion.so` → **Docs / Notes**
3. **Focused Field Sub-Role (`AXUIElement`):**
   * `kAXSubroleAttribute == "AXSearchField"` → override to **Search** profile (no trailing period, single line).
   * `kAXPlaceholderValueAttribute` / `kAXDescriptionAttribute` (e.g., `"Subject"`, `"Search"`, `"Message #general"`) → fine-grained sub-profile (e.g., Email Subject vs. Email Body).

### 5B. Splitting Style Between Deterministic Rules & KV-Cached Tiny Prompts

**Golden Rule for Local Latency (`llama.cpp` / `mlx-lm`):**
Prefix caching in both [`llama.cpp` (`--cache-prompt` / slot prefix affinity)](https://github.com/ggml-org/llama.cpp) and [`mlx-lm` (chunked KV prefix cache / disk-persisted prompt caches)](https://github.com/ml-explore/mlx-lm) requires a **byte-for-byte identical prefix starting at token 0**.
* **Keep the System Prompt 100% static** (~80–120 tokens covering filler removal, self-correction handling like *"Tuesday, wait no, Wednesday"*, sentinel preservation `«SNIP_N»`, and strict output-only rule). Never put app name, timestamp, or dynamic vocab in the system prompt—put them in a compact 1–2 line header at the top of the **user** turn.
* Result: The static system prompt stays permanently warm in KV cache, reducing TTFT on Apple Silicon from ~200–300ms to ~20–40ms.

### 5C. Concrete Profile Matrix

| Profile | Detection Signal | Tiny User Prompt Header (10–20 tokens) | Deterministic Post-Rules (0ms) |
|---|---|---|---|
| **Chat (Casual)** | Slack, Messages, Discord, `app.slack.com` | `STYLE: casual chat, concise, contractions ok, minimal punctuation.` | If single sentence ending in `.`, strip trailing `.` (preserve `?`, `!`). |
| **Email (Body)** | Mail, Superhuman, `mail.google.com` | `STYLE: clear professional email, paragraph breaks, greeting/signoff if spoken.` | Ensure sentence capitalization & terminal punctuation; normalize greeting newline (`Hi Name,\n\n`). |
| **Email (Subject)** | Email app + `AXPlaceholder` matches `Subject` | `STYLE: concise title-case email subject line.` | Strip trailing `.`, collapse newlines to space. |
| **IDE / Code** | VS Code, Cursor, Zed, Xcode | `STYLE: developer prose/code, preserve exact identifiers & technical casing.` | Protect backticks, `--flags`, `camelCase`/`snake_case`; prevent smart quotes (`“`→`"`) and em-dashes (`--`≠`—`). |
| **Terminal / CLI** | Ghostty, iTerm2, Terminal, Warp | **Bypass prose LLM** (or `STYLE: raw CLI/shell text, no prose polish.`) | Strip trailing `.`, disable auto-cap of first word, protect `--flags` and `/paths`. |
| **Notes / Docs** | Obsidian, Notion, Apple Notes, Google Docs | `STYLE: structured markdown notes, use bullets for lists.` | Normalize spoken bullets (`- `), clean spacing. |
| **AI Prompt** | `claude.ai`, `chatgpt.com` | `STYLE: clear structured prompt, preserve technical terms & numbered steps.` | Preserve code identifiers & line breaks. |
| **Search / URL** | `AXSubrole == AXSearchField` or address bar | **Bypass LLM** (ASR + phonetic dict only). | Strip trailing `.`, collapse whitespace/newlines. |

---

## Primary-Source References

1. **OpenAI Whisper Prompting & 224-Token Limit:** https://platform.openai.com/docs/guides/speech-to-text/prompting
2. **whisper.cpp (Prompting & GBNF Grammars):** https://github.com/ggml-org/whisper.cpp
3. **WhisperKit (CoreML Swift Whisper):** https://github.com/argmaxinc/WhisperKit
4. **FluidAudio (Apple Silicon Parakeet TDT + CTC Keyword Spotter & VocabularyRescorer):** https://github.com/FluidInference/FluidAudio & https://huggingface.co/FluidInference/parakeet-ctc-110m-coreml
5. **NVIDIA NeMo TurboBias / GPU-PB (Shallow Fusion Phrase Boosting):** https://arxiv.org/abs/2508.07014 & https://github.com/NVIDIA-NeMo/NeMo
6. **sherpa-onnx Hotwords (`modified_beam_search` + Aho-Corasick):** https://k2-fsa.github.io/sherpa/onnx/hotwords/index.html & https://github.com/k2-fsa/sherpa-onnx
7. **Moonshine ASR (`set_keyterms` / `set_context`):** https://github.com/moonshine-ai/moonshine
8. **Apple Speech Framework (`SpeechAnalyzer`, `DictationTranscriber`, `SFCustomLanguageModelData`):**
   - https://developer.apple.com/documentation/speech/speechanalyzer
   - https://developer.apple.com/documentation/speech/dictationtranscriber
   - https://developer.apple.com/documentation/speech/sfcustomlanguagemodeldata
9. **Phonetic RAG & LLM ASR Error Correction Papers:**
   - *Contextualization of ASR with LLM using phonetic retrieval-based augmentation*: https://arxiv.org/abs/2409.15353
   - *LLM-based Generative Error Correction for Rare Words with Synthetic Data and Phonetic Context*: https://arxiv.org/abs/2505.17410
   - *Contextual Biasing for ASR in Speech LLM with Common Word Cues*: https://arxiv.org/abs/2604.12398
   - CMU Pronouncing Dictionary: http://www.speech.cs.cmu.edu/cgi-bin/cmudict
10. **macOS Accessibility, Electron AX & Pasteboard Conventions:**
    - Electron `AXManualAccessibility`: https://www.electronjs.org/docs/latest/tutorial/accessibility
    - Apple `NSAccessibility.Attribute.document`: https://developer.apple.com/documentation/appkit/nsaccessibility/attribute/document
    - Transient Pasteboard Standard (`org.nspasteboard.TransientType`): http://nspasteboard.org/
11. **Open-Source Local Dictation & Voice-Coding Reference Implementations:**
    - VoiceInk (macOS native, PowerMode, AXSelectedText, Vision OCR context): https://github.com/Beingpax/VoiceInk
    - Handy (Rust/Tauri offline Whisper/Parakeet): https://github.com/cjpais/Handy
    - Talon Voice (deterministic code formatters & window context): https://talon.wiki/
12. **Local LLM KV Prefix Caching & Fast Matching Crates:**
    - `llama.cpp` server (`--cache-prompt`): https://github.com/ggml-org/llama.cpp
    - `mlx-lm` (Apple Silicon): https://github.com/ml-explore/mlx-lm
    - BurntSushi `aho-corasick` (Rust): https://github.com/BurntSushi/aho-corasick
