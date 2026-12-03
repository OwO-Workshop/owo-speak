# Product Design Document: OwO Mux & OwO Buddy

**OwO Mux** and **OwO Buddy** form **Layer 1** of **The OwO Line** (`OwO-Workshop/owo-mux`). OwO Mux is the native Apple Silicon desktop cockpit for running parallel coding agents locally and over SSH; OwO Buddy is its clean-room 2-color pixel companion kit.

---

## 1. Product Description

### OwO Mux
A native macOS Apple Silicon (`aarch64-apple-darwin`) Rust/GPUI desktop multiplexer built on Metal and `libghostty-vt 1.0`. It organizes parallel AI coding agents (`claude`, `codex`, `agy`, `opencode`, `goose`, `crush`, `aider`, or plain shells) across local PTYs and remote SSH (`tmux -CC`) hosts in one low-latency cockpit - paired with a right-hand Tickets panel (with 1-click worktree dispatch), passive Artifact discovery, an optional fail-closed MCP server, and a `0600` local control CLI (`owo-mux ctl`).

### OwO Buddy
An original, clean-room Apache-2.0 pixel-art companion kit (`IconPackId::OwOStandard`, 8 blocky Pincer-family critters on a `16x16` logical grid upscaled `4x` nearest-neighbor to `64x64` Retina) rendered inline in OwO Mux sidebar rows to communicate live session status (`Typing`, `Waving`, `Snoozing`, `Alarmed`) at a glance. Users can switch freely between `OwOStandard` (`OwO`) and `Agent (Auto)` live CLI icons.

### Who It Is For
- Apple Silicon Mac developers running 4-15+ parallel coding agent sessions locally and on remote SSH devboxes who want native Metal speed, zero prompt injection, iTerm2-grade CLI OAuth fidelity, and instant visual triage of which session needs attention.

### What It Is NOT
- **Not an Electron or WebView terminal:** Zero `xterm.js`, zero Chromium memory tax (`150-450+ MB` per window), and zero software rasterizer fallbacks.
- **Not an agent wrapper or prompt injector:** Agents run unmodified inside real native PTYs or remote `tmux -CC` panes. OwO Mux never edits `~/.claude`, `~/.codex`, or `~/.gemini` automatically (`SECURITY.md`, `ADR-0004`).
- **Not a cross-platform Intel/Linux/Windows GUI:** Targets Apple Silicon M-series Macs (`M1`-`M4+`, macOS 13+) exclusively for maximum Metal/Unified Memory/QoS efficiency.
- **Not a host for mutable harness scripts:** Does not bundle or auto-execute `$OWO_HOME/harness/` (`Option C` trust boundary).

---

## 2. Canonical Identity

| Surface | OwO Mux | OwO Buddy |
|---|---|---|
| **GitHub Repo** | `OwO-Workshop/owo-mux` | `OwO-Workshop/owo-mux` (runtime) + `OwO-Workshop/owo-spec` (`assets/owo-buddies/` master kit) |
| **Replaces** | `code-buddy` (retired cleanly per `TRADEMARK.md`) | Private Fitness Frenzy pack (`FitnessFrenzy`, deleted) + `CodeBuddyStandard` |
| **Rust Crates** | `crates/owo-mux-core` (`owo_mux_core`), `crates/owo-mux-app` (`owo_mux_app`) | `icon_packs.rs`, `buddies.rs`, `buddy_sprites.rs`, `standard_pack.rs` |
| **CLI / Binary** | `owo-mux` (`owo-mux ctl`, `owo-mux mcp`, `owo-mux health`) | Embedded in `owo-mux-app/assets/owo-buddies/` |
| **macOS App & Bundle ID** | `OwO Mux.app` · `dev.constdecimalserrno.owo-mux` | Rendered inside `OwO Mux.app` |
| **User Config** | `~/.config/owo/mux.toml` (1-release fallback to `~/.config/code-buddy/config.toml`) | Configured via `mux.toml` / Settings / `set_buddy_species` |
| **Control Socket & State** | `~/Library/Application Support/owo-mux/{control.sock,sessions.json,ambient.json}` | Persisted per session in `sessions.json` |
| **Repo Worktree Hook** | `.owo-mux/setup.sh` (1-release fallback to `.code-buddy/setup.sh`) | - |
| **Terminal Identity & Env** | `TERM_PROGRAM="OwOMux"`, `OWO_MUX_*` env vars, `owo/<n>-<slug>` branch prefix | `IconPackId::OwOStandard` (`"owo_standard"`) + `IconPackId::Agent` (`"agent"`) |
| **Distribution** | Developer-ID-signed, Apple-notarized, stapled `arm64` `.dmg` + `SHA256SUMS.txt` + Homebrew cask | Bundled in `OwO Mux.app` + editable Figma master (`fileKey: bzS5pV0RQojAI8gV93vyxj`) |
| **License** | Apache-2.0 (`templates/LICENSE-APACHE-2.0`) | Apache-2.0 (clean-room generator `generate_owo_buddies.py`) |

---

## 3. Architecture & Key Components

### Part 1: OwO Mux

Clean hexagonal separation between a pure-Rust, GUI-free core crate and the native macOS GPUI shell:

1. **Pure Core (`crates/owo-mux-core`):**
   - **Domain & State (`domain.rs`, `controller.rs`, `runtime.rs`):** `CockpitController`, `CockpitRuntime`, declarative `[agents.<id>]` profile registry (`agy`, `claude`, `codex`, `opencode`, `goose`, `crush`, `aider`, `zsh`), `OwoMuxConfig`, session persistence, and port traits (`TerminalBackend`, `SessionBackend`, `TicketSource`, `ControlServer`, `PowerAssertion`) with compile-time `sim` feature adapters for deterministic offline testing.
   - **Zero-Injection State Machine (`state_detector.rs`, `ADR-0002`):** 4-layer session status detector (`Running`, `NeedsAttention`, `Stopped`, `Error`) anchored on **OSC 7501** query-response (`ESC ] 7501 ; ? ST`), DECSET 1004 focus reporting, OSC `9`/`9;4`/`777`/`133` + BEL, and process/`tmux` liveness.
   - **Artifact Stream Discovery (`artifact_discovery.rs`):** Passively scans PTY output (bounded at `MAX_STREAM_LINE_BYTES = 2048`) for `📄 Artifact - <title>` blocks and `artifact pull <host>` hints with zero shell execution.
   - **Control & MCP Protocol (`control.rs`, `json.rs`):** JSON-RPC 2.0 handler splitting MCP `tools/call` into two capability tiers (25 default `customize` + `read` tools; 11 fail-closed opt-in `orchestrate` tools) plus the separate `ctl/call` allowlist (32 CLI commands) and non-blocking `health` heartbeat probe.
   - **Theme & Tokens (`theme.rs`, `terminal.rs`):** Default `ThemePreset::OwoBrass` mapped verbatim from `owo-spec/tokens/tokens.json` (`#101113` anodized window, `#17191D` milled panel, `#121417` recessed surface, `#C8A86B` satin brass primary accent, `#8DB4FF` starlight focus border, `#ECEAE4` warm ink, and unified 6-state status colors).
2. **Native Apple Silicon App Shell (`crates/owo-mux-app`):**
   - **GPUI Metal Panel Host (`cockpit_shell.rs`, `panels/`, `ADR-0001`):** Full-height Terminal Canvas backed by `libghostty-vt 1.0` (`ghostty_backend.rs`, swappable via `TerminalBackend`), Left Sidebar with inline `OwO Buddy` sprites, Right Drawer (`Tickets`, browser-first `Artifacts`, optional `WASM` panels), and Settings window.
   - **Local & Remote Session Backends (`local_pty.rs`, `remote_tmux.rs`, `host_config.rs`):** Direct native PTYs (`openpty`/`portable-pty`) locally; `tmux -CC` (Control Mode) over OpenSSH `ControlMaster`/`ControlPersist` remotely (with bounded `MAX_CONTROL_PATH_BYTES = 86` respecting macOS's 104-byte `sun_path` limit, plus optional `macos-aqua-tmux-bootstrap.sh` LaunchAgent so remote macOS Keychain OAuth works).
   - **Tickets & 1-Click Worktree Dispatch (`gh_tickets.rs`, `worktree_dispatch.rs`, `ADR-0003`):** Async `TicketSource` backed by locally authenticated `gh` CLI (sub-issues and Frontier/Active/Blocked triage), creating isolated git worktrees (`../<repo>-wt/issue-<n>`, branch `owo/<n>-<slug>`), running optional `.owo-mux/setup.sh`, and starting a clean agent session.
   - **Native Control Socket & Health CLI (`control_socket.rs`):** User-only Unix domain socket listener with `owo-mux ctl`, `owo-mux mcp` (stdio proxy), and `owo-mux health` (`2 s` bounded probe returning `ok`, `ui_stalled`, `not_running`, `disabled`, or `error`).

### Part 2: OwO Buddy

Clean-room 2-color pixel companion specification locked in `BRAND-KIT.md` §5.5 and `assets/owo-buddies/`:
- **Strict 2-color invariant (test-enforced):** Every frame uses strictly **2 opaque colors** - 1 flat signature token from `tokens/tokens.json` + Pure White (`#FFFFFF`) for eyes, `w` mouth, and floating pose text (`!`, `?`, `z`). Zero outlines, zero gradients, zero chroma-key hacks.
- **Chunky `16x16` logical grid @4x (`64x64` Retina):** Master atlas `owo-buddies-sheet.png` (`512x2048`), 8 per-character strips (`512x256`), crisp white `markers.png`, 8 SVG vector masters (`viewBox="0 0 16 16"`, `shape-rendering="crispEdges"`), JSON manifest (`owo-buddies.json`), and deterministic Apache-2.0 generator (`generate_owo_buddies.py`).
- **8-Character Pincer-Family Roster:** `pincer` (`#FF6A5C`, flagship crab), `owo_bot` (`#8DB4FF`), `neko` (`#7C5CFF`), `clack` (`#C8A86B`), `pip` (`#56D364`), `hex` (`#39C5CF`), `spark` (`#E3B341`), `wisp` (`#949494`).
- **4-Pose x 8-Frame Animation Contract:**
  - `Typing` (`Running`): `125 ms` (8 fps), 1 px wiggle, blink on frame 6.
  - `Waving` (`NeedsAttention`): `125 ms` (8 fps), 1-2 px hop, `^ w ^`, white `!`.
  - `Snoozing` (`Stopped`): `500 ms` (2 fps), uniformly dimmed ~62% luma (still 2 colors), `u _ u`, drifting `z`.
  - `Alarmed` (`Error`): `110 ms` (~9 fps), +/-1 px shake, startled eyes, flashing `?`.

---

## 4. Apple Silicon M-Series Performance Design

OwO Mux is engineered directly for `aarch64-apple-darwin` (`M1`-`M4+`) per [`policies/apple-silicon-performance.md`](../policies/apple-silicon-performance.md):

- **Metal / GPUI & Precompiled Shaders:** Renders directly on Metal at 120 Hz ProMotion (`< 8.3 ms` frame budget, `< 4 ms` CPU prep) and drops to event-driven `0 Hz` idle when quiet. Release builds compile with `-C target-cpu=apple-m1` and precompile/embed GPUI's `.metallib` shaders (`--no-default-features` when Xcode's Metal Toolchain is present).
- **Zero-Copy Unified Memory:** Glyph atlases, `OwO Buddy` sprite sheets (`512x2048`), and terminal cell snapshots stay in shared CPU/GPU memory (`MTLResourceStorageModeShared`) with pre-allocated scratch buffers.
- **P-Core vs E-Core Scheduling (`macos_qos.rs`):** Direct `pthread_set_qos_class_self_np` / `qos_class_self` FFI with RAII `ScopedThreadQos` (`!Send + !Sync`) dynamically routes active interactive PTY/VT readers to Performance cores (`QOS_CLASS_USER_INITIATED`) and background sessions, `control.sock` listeners, stderr drains, power probes, and ticket refreshes to Efficiency cores (`QOS_CLASS_UTILITY`).
- **Zero-Subprocess IOKit Power Management (`macos_power.rs`):** Acquires and releases `kIOPMAssertPreventUserIdleSystemSleep` directly via `IOPMAssertionCreateWithDescription` / `IOPMAssertionRelease` (RAII `Drop` cleanup, `kIOReturnNotFound` resilience) and probes AC/battery + external displays via `IOPSCopyPowerSourcesInfo` + `CGGetOnlineDisplayList` on `QOS_CLASS_UTILITY` threads - zero `caffeinate` or `pmset` subprocesses.
- **Benchmark-Gated `aarch64` NEON SIMD (`crates/owo-mux-core/src/simd.rs`):** Zero-dependency 64 B/iter (`4x uint8x16_t`) ARM64 NEON byte scanners (`find_byte`, `find_any_of_2`, `find_lt_u8`) accelerating VT escape/control-byte scanning, backed by in-tree scalar reference implementations, complete `// SAFETY:` proofs, exhaustive alignment/length tests (`0..=128` alignments, `0..=160` lengths), and a 2,000-case deterministic xorshift64 parity fuzz suite.
- **Committed Benchmark Suite:** 4 Cargo microbenchmarks (`vt_pipeline`, `snapshot_bench`, `multi_session_scaling`, `buddy_sprites_bench`) plus live macOS runtime energy/wakeup profiling (`scripts/bench-runtime-macos.sh`).

---

## 5. Security-to-a-Fault Threat Model & Invariants

Per [`policies/security.md`](../policies/security.md) and `ADR-0004` / `ADR-0005`:

| Surface | Threat | Enforced Invariant |
|---|---|---|
| **Zero-Network OwO Core (`CHARTER.md` Pillar 2)** | Host app making unintended network calls or opening LAN sockets | `OwO Mux.app` initiates and accepts zero network connections itself (strictly local `0600` Unix socket + loopback artifact server when mounted). Only user-launched coding agents, shells, `gh`, or SSH sessions running *inside* a user PTY touch the network. |
| **Control Socket (`control_socket.rs`)** | Local privilege escalation, symlink hijack, thread exhaustion, or hung listener | Parent dir `0o700`, socket `0o600` (`GROUP_AND_OTHER_BITS = 0o077` rejected), explicit non-symlink validation, `MAX_CONCURRENT_CONTROL_CLIENTS = 16` + `4` reserved health overflow slots, `MAX_CONTROL_MESSAGE_BYTES` (`1 MiB`) cap, `30 s` I/O timeout, and peer UID enforcement (`getpeereid()`). |
| **MCP Capability Split (`ADR-0004`)** | Untrusted repo running inside one pane hijacking sibling panes or reading secrets | `owo-mux mcp` is strictly opt-in (never auto-injected). Default tier exposes 25 `customize` + `read` tools only. Cross-session `orchestrate` (11 tools: `create_session`, `send_keys`, `read_terminal`, `dispatch_ticket`, `quit`, etc.) fails closed unless explicitly opted in on both app and MCP client (`allow_orchestrate = true` / `--allow-orchestrate`). |
| **PTY Environment Hygiene (`local_pty.rs`)** | Nested terminal/agent env leakage across sessions | Scrubs parent env vars (`TMUX`, `TMUX_PANE`, `TERM_PROGRAM_VERSION`, `ITERM_SESSION_ID`, plus per-agent `scrub_env` like `CLAUDECODE`) and spawns binaries via explicit argv arrays with zero shell interpolation. |
| **Signed & Notarized Release (`ADR-0005`)** | Gatekeeper bypass, tampered `.app` bundle, or secret exposure in CI | Every `v*` tag builds on `macos-15` with `--require-signing`, Developer ID Application + Hardened Runtime, `xcrun notarytool submit --wait`, `xcrun stapler staple`, and `SHA256SUMS.txt`. Signing secrets live strictly in GitHub Actions secrets decoded into an ephemeral per-run keychain destroyed in `if: always()`. |
| **Error & Comment Discipline (`RULE-025`)** | Panics on malformed VT/IPC/config input | `scripts/ci.sh check` enforces `cargo clippy --all-targets -- -D warnings` with denied `unwrap`/`expect`/`panic` on production crates and automated comment-ceiling verification. |

---

## 6. Interfaces & Integration Points

- **With OwO Spec:** Syncs `.owo-spec/` via `scripts/sync-spec.sh`, consumes `tokens/tokens.json` (`OwO Brass` theme), and copies clean-room `assets/owo-buddies/` from `owo-spec`.
- **With OwO Harness & OwO Monitor (Option C Bridge):**
  - Exposes `owo-mux ctl sessions create`, `owo-mux ctl artifact open --path <p> --title <t>`, and `owo-mux ctl keep-alive status` over `control.sock`.
  - Sets `TERM_PROGRAM="OwOMux"` in spawned PTYs and passively discovers `📄 Artifact - <title>` blocks via `ArtifactStreamScanner`.
  - Planned `MUX-07` opt-in bridge: single read-only `stat()` check for `$OWO_HOME/harness`, supervised visible-terminal "Install OwO Harness" onboarding action (zero silent config edits), and read-only `QOS_CLASS_UTILITY` parser for `$OWO_HOME/cache/usage.txt`.
- **With OwO Speak (Opt-In Encrypted `Transcripts` Tab Seam):**
  - `OwO Speak` encrypts all persisted meeting transcripts at rest using macOS Keychain / Secure Enclave keys (`AES-256-GCM` / `ChaCha20-Poly1305`) and never leaves plaintext transcripts on disk.
  - `OwO Mux`'s optional `Transcripts` tab connects exclusively over `OwO Speak`'s opt-in, `getpeereid()`-authenticated `0600` Unix domain socket (`~/Library/Application Support/owo-speak/control.sock`) to query or copy `Me` / `Others` transcript snippets into an agent session on demand - zero direct disk reads, zero threads/polling when unconfigured.
- **With OwO Helper (`OwO-Workshop/owo-hardware`):** OwO Helper probes `control.sock` (`<= 500 ms`) on `F13` Hop to call `owo-mux ctl sessions next-attention` / `sessions cycle next` before falling back to iTerm2/Ghostty.
- **With OwO Terminal (`MUX-06` Opt-In Bridge):** Disabled by default (`enabled = false`, zero background threads and zero IOKit calls when off). When enabled in `mux.toml`, maps aggregate cockpit state (`Error` -> `alert`, `NeedsAttention` -> `alert`/`working`, active `Running` -> `working`/`thinking`, clean stop -> transient `happy`, idle timeout -> `sleeping`) to OwO Terminal Wire Protocol v1 (`avatar.set`, `foley.play`, `rgb.set`).

---

## 7. Non-Goals & Open Architecture Decisions

### Non-Goals
- Shipping Intel `x86_64`, universal `lipo` binaries, or Linux/Windows desktop GUI builds.
- Embedding `OwO Harness` files inside `OwO Mux.app` or silently writing agent MCP/rules configs.
- Running a privileged root `disablesleep` daemon in v1 (clamshell sleep on battery is surfaced honestly in UI; long-running jobs belong on a remote SSH host or AC + external display).

### Open Architecture Decisions
1. **Docked Native `WKWebView` vs Browser-First Artifacts Tab:** `artifact_webview.rs` currently reserves the native `WKWebView` slot while the Artifacts drawer opens local/URL artifacts in the user's browser and tracks discovered links passively. Decide whether to mount docked `wry` WebViews behind an opt-in setting once strict sandbox/CSP and GPUI z-order constraints are verified.
2. **Custom Remote Rust Daemon vs `tmux -CC`:** `SessionBackend` keeps remote transport abstracted; `tmux -CC` remains v1 default for zero remote deployment and pre-existing session adoption, with a custom remote daemon deferred unless raw DCS/OSC 52 passthrough limits block real workflows.
3. **Phase 2 Native Apple Silicon HUD (`Option D`):** Evaluate consuming a shared read-only `owo-silicon-metrics` crate (`IOReport` / Mach) in `OwO Mux` alongside `$OWO_HOME/cache/usage.txt` so users can monitor CPU/GPU/ANE/burn rate directly in the cockpit chrome.
