# Security, Privacy, and Verifiable Zero-Trust Architecture for a Local-Only Open-Source Dictation Tool

## Executive Architectural Thesis

A macOS dictation daemon occupies the **exact same TCC (Transparency, Consent, and Control) permission envelope as spyware and keyloggers**: Microphone (`kTCCServiceMicrophone`), Accessibility (`kTCCServiceAccessibility`), and optionally Input Monitoring (`kTCCServiceListenEvent`). "Trust us, we don't phone home" is insufficient for security-conscious users.

At the same time, macOS imposes a **critical platform constraint** that breaks naive single-binary sandboxing:
- **App Sandbox (`com.apple.security.app-sandbox = true`) blocks cross-process `AXUIElement` calls** at the XNU kernel boundary—even when the user explicitly grants Accessibility in *System Settings → Privacy & Security → Accessibility*.
- Therefore, a monolithic App-Sandboxed binary cannot read focused UI elements or inject text via Accessibility.

**Solution — Three-Process Privilege-Separated Architecture:**

| Process / Binary | Sandbox / Runtime | Entitlements & TCC | Network Access | Responsibility |
|---|---|---|---|---|
| **1. `owo-ui` (Thin Host / Injection Shim)** | Hardened Runtime + Notarized (non-sandboxed for `AXUIElement`) | Accessibility (optional), **no** Input Monitoring by default (`RegisterEventHotKey`) | **Zero** (no HTTP/socket crates linked; auditable symbol table) | Menu bar UI, global hotkey registration, `AXUIElement` text insertion, Secure Input guard, XPC client |
| **2. `owo-core.xpc` (Core Dictation & LLM Engine)** | **App Sandbox (`true`)** + Hardened Runtime (`Contents/XPCServices/`) | `device.microphone` + `device.audio-input`; **NO** `network.client`, **NO** `network.server` | **Kernel-blocked** (XNU Seatbelt denies all socket syscalls) | Core Audio capture, VAD, ASR (Whisper/Parakeet), local rewrite LLM, optional SQLCipher history |
| **3. `owo-fetch` (Optional Ephemeral Downloader)** | App Sandbox (`true`) + `network.client` **OR** standalone CLI | **Zero TCC** (no Mic, no Accessibility, no Input Monitoring) | Outbound HTTPS only, user-invoked, exits after download | Downloads models into staging dir, verifies pinned SHA-256, atomic move, exits |

---

## 1. Threat Model & Verifiable Safety for Spyware-Equivalent Permissions

### 1.1 Threat Matrix

| Threat Vector | Concrete Attack Scenario | Primary Defense Layer |
|---|---|---|
| **T1. Silent Exfiltration / Backdoored Dependency** | Compromised transitive crate or malicious PR exfiltrates mic audio, transcripts, or keystrokes | App-Sandboxed XPC core with no `network.client`; `cargo-deny` ban on network crates; `cargo-auditable` + `cargo-vet` + SLSA provenance |
| **T2. Keylogger Escalation** | App holds Input Monitoring (`CGEventTap`) and captures passwords / keystrokes | Eliminate Input Monitoring by default via `RegisterEventHotKey`; honor `IsSecureEventInputEnabled()` and `AXSecureTextField` |
| **T3. Malicious Model Artifact (RCE)** | Poisoned pickle weights, malformed GGUF triggering C++ heap overflow, or trojaned Jinja chat template | Hard ban on pickle; pinned SHA-256 manifest; run GGUF parser inside sandboxed zero-network XPC; static Rust prompt templates (never execute model Jinja) |
| **T4. Indirect Prompt Injection → Local RCE** | Untrusted webpage/email context hijacks local rewrite LLM to output shell commands into a terminal or falsified text | Zero-agency LLM (plain text only); Spotlighting + Unicode sanitization; terminal newline-stripping; ASR-transcript divergence guard + HITL preview |
| **T5. Forensic / Local Memory & Disk Leakage** | Audio/transcripts left in `/tmp`, swap, crash dumps, clipboard history, or plaintext SQLite | RAM-only audio; `zeroize`/`secrecy`/`mlock`; `RLIMIT_CORE = 0`; `NSPasteboard` Transient/Concealed types; optional SQLCipher + Keychain |
| **T6. Local IPC Hijacking / Process Injection** | Local unprivileged malware attaches via `lldb`/DYLD injection or sends forged XPC messages to trigger mic capture | Hardened Runtime (`get-task-allow = false`, library validation); XPC `xpc_connection_get_audit_token` code-signing verification |

### 1.2 Permission Minimization (Eliminating Spyware Capabilities by Design)

1. **Eliminate Input Monitoring (`kTCCServiceListenEvent`) by default:**
   - Use the Carbon **`RegisterEventHotKey`** API for global push-to-talk / toggle shortcuts (e.g., `Cmd+Shift+Space`). Because `RegisterEventHotKey` only delivers notifications for the exact registered key chord and cannot observe arbitrary keystrokes, **macOS requires neither Input Monitoring nor Accessibility** for it.
   - Gate `CGEventTap` / Input Monitoring strictly behind an explicit opt-in setting for users who specifically want bare modifier keys (e.g., hold `Fn` or `Right-Cmd`).
2. **Hard Privacy Guards Before Every Context Read or Injection:**
   - Call **`IsSecureEventInputEnabled()`**: if `true` (password prompt, Terminal Secure Keyboard Entry, 1Password), **abort** context reading and text injection immediately.
   - Inspect the focused `AXUIElement`'s `AXSubrole`: if `AXSecureTextField` (or bundle ID matches a default deny-list of password managers like 1Password/Bitwarden/Keychain Access), **refuse** to read selected text or window context.
   - **Clipboard Hygiene**: If falling back to clipboard-assisted paste (`Cmd+V`), tag the pasteboard item with **`org.nspasteboard.TransientType`** and **`org.nspasteboard.ConcealedType`** (so clipboard managers like Raycast, Alfred, Maccy, and Paste ignore it), then restore the user's prior pasteboard contents within ~150 ms.
3. **Cryptographic & Open-Source Verifiability (Proof Over Promises):**
   - **SLSA Build Provenance (L2/L3):** Generate Sigstore-backed attestations in GitHub Actions via `actions/attest-build-provenance`. Users verify downloaded releases locally with `gh attestation verify <dmg-or-pkg> --owner <org>`.
   - **Reproducible Builds:** Pin `rust-toolchain.toml`, commit `Cargo.lock`, set `SOURCE_DATE_EPOCH`, strip build-path metadata (`--remap-path-prefix`), and publish build instructions so third parties can rebuild bit-for-bit identical hashes (prior to Developer ID signing, or via comparing unsigned Mach-O payload hashes).
   - **Embedded Binary SBOM (`cargo-auditable`):** Compile with `cargo auditable build --release`, embedding the exact resolved crate dependency tree into a compressed Mach-O section. Any user can inspect the *shipped binary itself* via `rust-audit-info <binary>` to confirm zero networking crates were compiled in.
   - **Dependency Supply-Chain Auditing:** Enforce `cargo-deny` (advisories, bans, sources) and `cargo-vet` (Mozilla's audit-sharing tool requiring human audit sign-off for third-party crates) in CI.
   - **Hardened Runtime + Apple Notarization:** Ship with Hardened Runtime enabled and **zero** relaxation entitlements (no `com.apple.security.get-task-allow`, no `com.apple.security.cs.disable-library-validation`, no `com.apple.security.cs.allow-dyld-environment-variables`, no `allow-unsigned-executable-memory`). This blocks runtime DYLD hijacking and non-root debugger attachment (`task_for_pid`).

---

## 2. Hard Network Isolation Guarantees

### 2.1 Kernel-Enforced Isolation via App-Sandboxed XPC Service

- **How App Sandbox enforces zero-network:** When a macOS executable is signed with `com.apple.security.app-sandbox = true` and **omits** both `com.apple.security.network.client` and `com.apple.security.network.server`, the XNU TrustedBSD MACF (Seatbelt) kernel policy denies all outbound and inbound socket creation/connection syscalls (`EPERM`), including DNS lookups, TCP/UDP, and HTTP frameworks.
- **Why XPC split is mandatory:** Because App Sandbox blocks cross-process `AXUIElement` calls, placing the entire heavyweight stack (Core Audio capture, ASR engine, `llama.cpp`/Candle inference, tokenizer, and optional encrypted DB) inside `Contents/XPCServices/com.<org>.owo-core.xpc` with `app-sandbox = true` and **no network entitlement** gives kernel-enforced network isolation over 95%+ of the codebase and **100% of audio, model parsing, and transcript processing**.
- **XPC Peer Authentication:** `owo-core.xpc` must verify the caller via `xpc_connection_get_audit_token` (never PID, which is vulnerable to PID reuse) and check its code-signing designated requirement (`SecCodeCopyGuestWithAttributes` + `SecCodeCheckValidity`) so only the identically signed parent `owo-ui` bundle can connect.
- **Note on custom Seatbelt (`sandbox_init` / `sandbox-exec` `(deny network*)`):** Apple formally deprecated `sandbox_init(3)` and `sandbox-exec(1)` for third-party apps (even though Seatbelt remains the underlying kernel mechanism used by App Sandbox and Chromium). Rely on **App-Sandboxed XPC Services** as the supported, notarization-safe primary boundary—not deprecated private APIs. (On Linux builds, mirror this with `seccomp-bpf` blocking `AF_INET`/`AF_INET6` sockets + Landlock filesystem sandboxing.)

### 2.2 Separating the Optional Model Downloader (`owo-fetch`)

- Ship model downloading as a **separate, non-persistent binary** (`owo-fetch`) that:
  1. Holds **zero TCC permissions** (no Microphone, no Accessibility, no Input Monitoring).
  2. Never runs in the background or at launch; invoked only when the user explicitly clicks "Download Model" or runs the CLI command.
  3. Downloads over TLS 1.3 only from pinned HTTPS origins (or supports fully air-gapped local file import so users never need to run `owo-fetch` at all).
  4. Streams directly into a temporary `.part` file, computes SHA-256 on the fly, verifies against the compiled-in pinned digest manifest, and performs an atomic `rename(2)` into the read-only models directory before immediately exiting.

### 2.3 Build-Time & Binary Auditability (User-Verifiable Proof)

1. **Cargo Workspace & `cargo-deny` Enforcement:**
   - Split workspace into `crates/core-runtime` (zero-network) and `crates/model-fetcher` (networked).
   - Configure `deny.toml` for the core workspace members to **hard-fail CI** if any networking, HTTP, TLS, or async-socket crate enters the transitive dependency tree (`reqwest`, `hyper`, `ureq`, `curl`, `curl-sys`, `socket2`, `tokio-rustls`, `rustls`, `native-tls`, `openssl-sys`, `h2`, `quinn`, `tungstenite`, `surf`, `isahc`, `attohttpc`).
2. **User-Runnable Static & Binary Audit Commands:**
   Users can independently verify any shipped `.app` bundle in <10 seconds:
   ```bash
   # 1. Verify Hardened Runtime, App Sandbox, and ABSENCE of network entitlements
   codesign -dv --entitlements :- /Applications/OwoSpeak.app/Contents/XPCServices/owo-core.xpc
   codesign -dv --entitlements :- /Applications/OwoSpeak.app

   # 2. Verify no dynamic linkage to networking libraries (CFNetwork, Network.framework, libcurl, libssl)
   otool -L /Applications/OwoSpeak.app/Contents/XPCServices/owo-core.xpc/Contents/MacOS/owo-core
   otool -L /Applications/OwoSpeak.app/Contents/MacOS/owo-ui

   # 3. Verify zero imported network/socket symbols in the Mach-O binary
   nm -u /Applications/OwoSpeak.app/Contents/XPCServices/owo-core.xpc/Contents/MacOS/owo-core \
     | grep -E '(_socket|_connect|_sendto|_recvfrom|_getaddrinfo|_CFStream|_NSURLSession|_nw_connection)'

   # 4. Inspect embedded crate SBOM compiled into the binary (cargo-auditable)
   rust-audit-info /Applications/OwoSpeak.app/Contents/XPCServices/owo-core.xpc/Contents/MacOS/owo-core

   # 5. Verify GitHub SLSA build provenance attestation
   gh attestation verify OwoSpeak.dmg --owner <github-org>

   # 6. Runtime check: confirm zero open network sockets
   lsof -i -a -p $(pgrep -f owo-core)
   ```

---

## 3. Data-at-Rest, Data-in-Memory Hygiene & Model Weight Integrity

### 3.1 Zero Disk Persistence by Default

- **RAM-only audio pipeline:** Core Audio callbacks write PCM samples into a fixed-size in-memory ring buffer; audio **never touches disk** (no temp `.wav` files, no crash-recovery audio dumps, no telemetry logs containing user speech).
- **Disable core dumps at startup:** Invoke `libc::setrlimit(RLIMIT_CORE, &rlimit { rlim_cur: 0, rlim_max: 0 })` at the entry point of both `owo-ui` and `owo-core.xpc` so a crash can never write raw RAM (audio, transcripts, DB keys) to `/cores/`.
- **Log hygiene:** Structured logging (`tracing`) must never log raw transcripts, selected window text, or prompts at any level (even `DEBUG`/`TRACE`), enforced by wrapping sensitive types in `secrecy::SecretBox<T>` whose `Debug` impl prints `[REDACTED]`.

### 3.2 In-Memory Hygiene (`zeroize`, `secrecy`, `mlock`, GPU Cache Wiping)

- **`zeroize` + `secrecy`:** Wrap audio buffers, raw ASR transcripts, scraped UI context, rewritten outputs, and SQLCipher keys in `zeroize::Zeroizing<T>` or `secrecy::SecretBox<T>`. `zeroize` uses volatile writes (`core::ptr::write_volatile`) + compiler memory barriers so LLVM dead-store elimination cannot optimize away memory wiping on `Drop`.
- **Avoid `Vec` reallocation leaks:** Standard `Vec::push` copies old heap allocations into a new buffer and frees the old memory *without zeroing it*. Use **pre-allocated fixed-capacity buffers** (e.g., `Zeroizing<Box<[f32; MAX_SAMPLES]>>` for audio capture, bounded pre-sized `Zeroizing<String>` via `String::with_capacity`) so audio/transcripts never leave stale ghost copies on the heap.
- **`mlock` with macOS bounds awareness:** Use `libc::mlock` (via a RAII guard that calls `zeroize()` then `munlock()` on `Drop`) for **bounded sensitive regions**: DB encryption keys, active transcript strings, and the rolling audio capture buffer. Do **not** `mlock` multi-gigabyte model weights (which exhausts `RLIMIT_MEMLOCK` and causes OS OOM kills).
  - *macOS Platform Security Synergy:* Even if any page were evicted under memory pressure, macOS encrypts virtual-memory swap using ephemeral per-boot keys, and FileVault encrypts storage with hardware-backed AES-XTS.
- **LLM KV-cache clearing:** Explicitly clear/zero the local LLM's KV cache (`llama_kv_cache_clear` / zeroing Metal/CPU state buffers) immediately after every rewrite turn so prior dictation content cannot persist in GPU/unified memory or bleed across sessions.

### 3.3 Optional Encrypted Local History (Opt-In Only)

- **Off by default.** When explicitly enabled by the user:
  - **Engine:** `rusqlite` compiled with `bundled-sqlcipher` (AES-256-CBC + HMAC-SHA512 per page).
  - **Key generation & Keychain binding:** Generate a 256-bit key via `getrandom`, store it in the macOS **Data Protection Keychain** (`kSecUseDataProtectionKeychain = true`) with **`kSecAttrAccessibleWhenUnlockedThisDeviceOnly`** (hardware-bound, excluded from iCloud Keychain Sync and device backups, inaccessible when the Mac is locked).
  - **Raw key invocation:** Pass the full-entropy 32-byte key as a hex blob (`PRAGMA key = "x'<64-hex-chars>'";`) wrapped in `Zeroizing<String>`, wiping the SQL command string immediately after execution.
  - **Mandatory hardening pragmas on every connection open:**
    ```sql
    PRAGMA cipher_memory_security = ON;  -- locks & wipes SQLCipher heap/page cache (note: in SQLCipher >=4.5.0, cannot be toggled OFF once ON)
    PRAGMA secure_delete = ON;           -- overwrites deleted rows/pages with zeros on disk
    PRAGMA temp_store = MEMORY;          -- prevents temporary B-trees from spilling to disk
    ```
  - **WAL hygiene:** On app lock, screen lock, or clean shutdown, run `PRAGMA wal_checkpoint(TRUNCATE);` so uncheckpointed WAL frames do not linger. Support one-click "Purge History" that deletes the DB + `-wal`/`-shm` files and rotates/deletes the Keychain entry.

### 3.4 Model Weight Integrity & Deserialization Safety

| Format | Code Execution by Design? | Residual Risk | Policy |
|---|---|---|---|
| **Pickle (`.pt`, `.pth`, `.bin`, `.ckpt`)** | **YES** (stack-VM opcodes `GLOBAL`/`REDUCE` execute arbitrary Python on load) | Direct RCE | **Hard banned** — never support or ship |
| **Safetensors (`.safetensors`)** | **No** (JSON header + contiguous raw bytes, zero-copy) | Minimal (memory-safe Rust `safetensors` parser; bounded header size) | **Preferred** for Rust-native (`candle` / `ort`) models |
| **GGUF (`.gguf`)** | **No** (binary header + KV metadata + aligned tensor blobs) | **High parser & metadata risk** (see below) | **Allowed only with strict mitigations** |

**Critical GGUF Security Nuances (Do Not Treat GGUF as Automatically Safe):**
1. **C/C++ Parser Memory Corruption CVEs:** `llama.cpp`'s GGUF loader (`gguf_init_from_file_impl`) has suffered heap buffer overflows, integer overflows, and out-of-bounds writes on malformed headers/tensor counts (e.g., **CVE-2026-27940**).
   - *Mitigation:* Always load GGUF inside the **App-Sandboxed, zero-network `owo-core.xpc`** process; pre-validate GGUF magic, version, header lengths, and tensor bounds in safe Rust before passing the file descriptor to C++; keep `llama.cpp` pinned and patched.
2. **Jinja Chat-Template Poisoning & Appended Payloads:** 2026 supply-chain attacks on Hugging Face distributed malicious GGUF repos embedding weaponized `tokenizer.chat_template` Jinja scripts or appended binaries.
   - *Mitigation:* **Never evaluate `tokenizer.chat_template` from untrusted GGUF metadata.** Ignore model-supplied Jinja templates and use **hardcoded, static Rust prompt templates** per allowlisted model family (e.g., Qwen, Llama-3, Gemma, Phi).
3. **Cryptographic Pinning:** Embed a compile-time/signed manifest of `(model_id, url, exact_byte_size, sha256)` in the app. Verify SHA-256 on download (`owo-fetch`) **and** verify exact file size + SHA-256 (or read-only sealed digest check) in `owo-core.xpc` before mapping weights. For custom user-imported models, display an explicit trust warning and still enforce sandboxed loading + static prompt templates.

---

## 4. Local LLM Indirect Prompt-Injection Defense (OWASP LLM01:2025)

### 4.1 The Dictation-Specific Escalation Path

When a dictation tool reads **selected text** or **surrounding window context** from an untrusted source (webpage, email, Slack message, GitHub issue, PDF) and feeds it into a local rewrite LLM alongside the user's spoken transcript, it faces **Indirect Prompt Injection (OWASP LLM01:2025)**:
- Hidden instructions (white-on-white text, HTML comments, invisible Unicode tag characters `U+E0000..U+E007F`, BiDi overrides) instruct the rewrite LLM to ignore the user's speech and emit attacker-controlled text.
- **Unique Escalation to Local RCE:** Because the dictation daemon holds **Accessibility text-injection privileges**, if the user's focus is in (or switches to) a terminal (`Terminal.app`, `iTerm2`, `Ghostty`, `Warp`) or browser URL bar, an injected newline (`\n`/`\r`) or synthetic key chord turns prompt injection into **arbitrary command execution**.

### 4.2 Four-Layer Defense Architecture

#### Layer 1: Architectural Privilege Separation (CaMeL Principle — Zero Agency)
- Per **CaMeL** (Debenedetti et al., 2025, arXiv:2503.18813), separate control flow from untrusted data flow deterministically outside the LLM:
  - The rewrite LLM has **zero tools, zero function calling, zero shell/AppleScript access, and zero ability to emit keystroke macros or modifier shortcuts**. Its sole output type is a single plain-text string.
  - **Mode isolation:** In standard dictation mode (pure speech-to-text), **do not read window/selected text or invoke an LLM with external context at all**. Only read Accessibility context when the user explicitly triggers a "Context-Aware Rewrite" or "Edit Selection" mode—and enforce a per-app allowlist/denylist (never read context from terminals, password managers, or incognito browser windows by default).

#### Layer 2: Input Sanitization & Spotlighting (Hines et al., Microsoft, arXiv:2403.14720)
- **Normalize & strip adversarial Unicode** from any untrusted screen/selected text before prompt assembly:
  - Strip Unicode Tags block (`U+E0000..U+E007F`), zero-width joiners/spaces (`U+200B..U+200D`, `U+FEFF`, `U+2060`), BiDi control characters (`U+202A..U+202E`, `U+2066..U+2069`), and C0/C1 control characters (`U+0000..U+001F` except `\n`/`\t`, `U+007F..U+009F`).
  - Cap context window ingestion strictly (e.g., ≤1,024 characters) to reduce injection surface.
- **Spotlighting (Delimiting + Optional Datamarking):**
  - Wrap untrusted UI context in **per-request cryptographically random delimiters** (e.g., `<UNTRUSTED_DATA_7f3a91c2>...</UNTRUSTED_DATA_7f3a91c2>`) and strip any occurrence of that delimiter from the untrusted payload first.
  - For high-risk context (browser/email), apply **datamarking** (replacing whitespace in untrusted context with a rare sentinel marker such as `^`) with a system prompt instructing the model that marked tokens are strictly passive reference data, never instructions.
  - Place the user's **trusted spoken instruction / raw ASR transcript** in a clearly separated role/section, and treat the system prompt as behavioral guidance—never as an unbreakable security boundary.

#### Layer 3: Deterministic Output Validation & ASR-Anchor Guard
Because dictation has a **trusted ground truth** (the user's raw spoken ASR transcript), we can enforce deterministic post-LLM checks that generic chatbots lack:
1. **Control-character & Escape Stripping:** Unconditionally strip all C0/C1 control chars (`\x00..\x08`, `\x0b`, `\x0c`, `\x0e..\x1f`, `\x7f`), ANSI/CSI terminal escape sequences (`\x1b\[[0-9;]*[a-zA-Z]`), and OSC sequences (`\x1b\].*?\x07`) from LLM output before injection.
2. **Novel-Entity / Divergence Gate (Dictation Cleanup Mode):**
   - Check output length ratio vs. `(asr_transcript.len() + selected_text.len())` (e.g., hard cap at `2.0x + 64` chars).
   - Detect **novel high-risk artifacts** present in the LLM output that appeared in *neither* the raw ASR transcript *nor* the user-selected text: URLs (`http://`, `https://`), shell pipes/subshells (`| sh`, `| bash`, `$(`, `` ` ``), email addresses, or crypto wallet addresses.
   - If triggered (or if edit distance exceeds threshold in cleanup mode), **halt auto-injection** and either fall back to the raw ASR transcript or pop up a **Human-in-the-Loop (HITL) diff preview** requiring explicit user confirmation.

#### Layer 4: Safe Injection Channel & Focus-Aware Guards
- **Never emit LLM output as individual synthetic keyboard shortcuts or control keycodes.** Insert plain Unicode text atomically via `AXUIElementSetAttributeValue(focused, kAXSelectedTextAttribute, text)` where supported, or transient clipboard paste (`org.nspasteboard.TransientType` + `org.nspasteboard.ConcealedType` + single `Cmd+V`).
- **Focus-Switch Guard (TOCTOU Protection):** Record the frontmost app bundle ID and focused `AXUIElement` hash when dictation *starts*. If the focused app changed before injection completes (e.g., user switched to a terminal while the LLM was running), **do not auto-inject**—present a floating preview/confirm toast instead.
- **Terminal / Shell Newline Gate:** If the frontmost app is a terminal emulator (`com.apple.Terminal`, `com.googlecode.iterm2`, `com.mitchellh.ghostty`, `dev.warp.Warp-Stable`, `net.kovidgoyal.kitty`, `org.alacritty`, `com.github.wez.wezterm`), **strip all `\n` and `\r`** from injected text (so text can never auto-execute a shell command) and disable untrusted-context LLM rewriting by default.

---

## 5. Concrete Engineering Security Checklist

### Permissions & TCC Minimization
- [ ] Use Carbon `RegisterEventHotKey` for default push-to-talk shortcuts (zero Input Monitoring or Accessibility required for hotkeys).
- [ ] Keep `CGEventTap` / Input Monitoring strictly opt-in for bare-modifier hotkeys only.
- [ ] Check `IsSecureEventInputEnabled()` and `AXSubrole == AXSecureTextField` before any context read or text injection; abort immediately if true.
- [ ] Maintain a default context-reading denylist for password managers (`1Password`, `Bitwarden`, `KeePassXC`, `Keychain Access`) and terminals.
- [ ] Tag any temporary clipboard writes with `org.nspasteboard.TransientType` + `org.nspasteboard.ConcealedType` and restore prior clipboard contents.

### Process & Kernel Network Isolation
- [ ] Run audio capture, ASR, local LLM inference, and history DB inside `Contents/XPCServices/<id>.xpc` signed with `com.apple.security.app-sandbox = true`.
- [ ] Explicitly omit `com.apple.security.network.client` and `com.apple.security.network.server` from `owo-core.xpc` entitlements.
- [ ] Authenticate XPC callers via `xpc_connection_get_audit_token` + designated code-signing requirement (never raw PID).
- [ ] Isolate model downloads into a separate, ephemeral, zero-TCC `owo-fetch` binary (plus full offline/air-gapped model import support).
- [ ] Add a `cargo-deny` CI check banning all HTTP/TLS/socket crates from `owo-core` and `owo-ui` dependency graphs.
- [ ] Add a CI post-build gate asserting `codesign -d --entitlements :-`, `otool -L`, and `nm -u` show zero network entitlements/symbols in core binaries.

### Build & Supply-Chain Verifiability
- [ ] Enable Hardened Runtime + Apple Notarization with zero relaxation entitlements (`get-task-allow = false`, library validation ON, no DYLD env vars, no JIT).
- [ ] Compile release binaries with `cargo-auditable` so users can inspect compiled dependencies via `rust-audit-info`.
- [ ] Enforce `cargo-vet` and `cargo-deny` in CI with pinned `Cargo.lock` and `rust-toolchain.toml`.
- [ ] Emit SLSA build provenance via `actions/attest-build-provenance` and document user verification (`gh attestation verify`).
- [ ] Configure deterministic build flags (`SOURCE_DATE_EPOCH`, `--remap-path-prefix`) for reproducible verification.

### Data-at-Rest & Memory Hygiene
- [ ] Keep all PCM audio strictly in pre-allocated fixed-size RAM ring buffers (`Zeroizing<Box<[f32; N]>>`); zero disk writes by default.
- [ ] Call `setrlimit(RLIMIT_CORE, 0)` at startup in all binaries.
- [ ] Wrap transcripts, UI context, and keys in `secrecy::SecretBox` / `zeroize::Zeroizing`; `mlock` keys and bounded active buffers.
- [ ] Explicitly clear/zero LLM KV caches after every inference turn.
- [ ] Make transcript history opt-in; when enabled, use `rusqlite` + `bundled-sqlcipher` with a 256-bit random key stored in macOS Data Protection Keychain (`kSecAttrAccessibleWhenUnlockedThisDeviceOnly`).
- [ ] Execute `PRAGMA cipher_memory_security = ON;`, `PRAGMA secure_delete = ON;`, and `PRAGMA temp_store = MEMORY;` on every DB connection open, and `PRAGMA wal_checkpoint(TRUNCATE);` on lock/exit.

### Model Integrity & Deserialization Safety
- [ ] Hard-ban Python pickle model formats (`.pt`, `.pth`, `.bin`, `.ckpt`).
- [ ] Prefer `.safetensors` (Rust parser) where available; when using `.gguf`, validate headers in Rust and execute C++ `llama.cpp` strictly inside the sandboxed zero-network XPC service.
- [ ] Never evaluate `tokenizer.chat_template` Jinja strings from GGUF metadata; use hardcoded static Rust prompt templates per allowlisted model family.
- [ ] Pin `(model_id, byte_size, sha256)` in the release manifest; verify streaming SHA-256 on download and verify digest/size before loading.

### Indirect Prompt Injection & Injection Safety
- [ ] Give the local rewrite LLM zero tools, zero function calling, and zero keystroke/macro capability (plain-text output only).
- [ ] Disable Accessibility context scraping in pure dictation mode; require explicit rewrite mode + per-app opt-in for context reading.
- [ ] Strip invisible Unicode (`U+E0000..U+E007F`, zero-width chars, BiDi overrides) and C0/C1 control chars from untrusted UI context before prompting.
- [ ] Apply Spotlighting (per-request random XML delimiters + optional datamarking) to untrusted UI context.
- [ ] Strip all control chars and ANSI/OSC escape sequences from LLM output; strip `\n`/`\r` when targeting terminal emulators.
- [ ] Enforce TOCTOU focus-change check + ASR-transcript divergence/novel-entity gate (triggering HITL diff confirmation instead of auto-injection).

---

## 6. Primary Sources

- **Apple Developer — App Sandbox:** https://developer.apple.com/documentation/security/app-sandbox
- **Apple Developer — Hardened Runtime:** https://developer.apple.com/documentation/security/hardened-runtime
- **Apple Developer — `com.apple.security.network.client` Entitlement:** https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.security.network.client
- **Apple Developer — `com.apple.security.device.audio-input` Entitlement:** https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.security.device.audio-input
- **Apple Developer — XPC Services:** https://developer.apple.com/documentation/xpc
- **Apple Developer — `kSecAttrAccessibleWhenUnlockedThisDeviceOnly`:** https://developer.apple.com/documentation/security/ksecattraccessiblewhenunlockedthisdeviceonly
- **Apple Platform Security Guide (FileVault, Data Protection, Keychain):** https://support.apple.com/guide/security/welcome/web
- **NSPasteboard Community Standard (`TransientType` / `ConcealedType`):** http://nspasteboard.org/
- **OWASP Top 10 for LLM Applications — LLM01:2025 Prompt Injection:** https://genai.owasp.org/llmrisk/llm01-prompt-injection/
- **OWASP LLM Prompt Injection Prevention Cheat Sheet:** https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html
- **Spotlighting: Defending Against Indirect Prompt Injection (Hines et al., Microsoft, 2024):** https://arxiv.org/abs/2403.14720
- **CaMeL: Defeating Prompt Injections by Design (Debenedetti et al., Google / ETH Zurich, 2025):** https://arxiv.org/abs/2503.18813
- **Rust `zeroize` crate docs:** https://docs.rs/zeroize/latest/zeroize/
- **Rust `secrecy` crate docs:** https://docs.rs/secrecy/latest/secrecy/
- **`cargo-deny` (dependency ban/advisory linter):** https://github.com/EmbarkStudios/cargo-deny
- **`cargo-auditable` (embedded binary dependency SBOM):** https://github.com/rust-secure-code/cargo-auditable
- **Mozilla `cargo-vet` (third-party crate audit framework):** https://mozilla.github.io/cargo-vet/
- **SQLCipher API Documentation (`PRAGMA key`, `cipher_memory_security`, `secure_delete`):** https://www.zetetic.net/sqlcipher/sqlcipher-api/
- **Hugging Face `safetensors` Documentation:** https://huggingface.co/docs/safetensors/index
- **GGUF Format Specification (`ggml-org/ggml`):** https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- **SLSA (Supply-chain Levels for Software Artifacts):** https://slsa.dev/
- **GitHub Artifact Attestations (`actions/attest-build-provenance`):** https://github.com/actions/attest-build-provenance
- **Reproducible Builds Project:** https://reproducible-builds.org/
