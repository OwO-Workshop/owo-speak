# OwO Speak (`OwO-Workshop/owo-speak`) — Agent Rules

Part of **The OwO Line** (`OwO-Workshop`). The master charter and policies synced into `.owo-spec/` (`CHARTER.md`, `policies/security.md`, `policies/apple-silicon-performance.md`, `tokens/tokens.json`) are binding — never hand-edit `.owo-spec/`.

## Non-Negotiable Core Pillars

1. **100% Free & Open Source Forever (`Apache-2.0`, No-CLA):** Zero telemetry, zero analytics, zero phone-home, zero cloud ASR/LLM dependencies, zero SaaS/account walls, zero proprietary blobs/fonts/sprites.
2. **Security-Focused to a Fault (Fail Closed):**
   - `0700` on config/state/cache/transcript/socket directories; `0600` on sockets, caches, configs, and transcript files.
   - Core runtime crates (`owo-core`, `owo-audio`, `owo-asr`, `owo-llm`, `owo-dictation`, `owo-macos`, `owo-ui`, `owo-core-xpc`) must **never** link HTTP/TLS/socket networking crates (enforced via `cargo-deny` + CI audit). Only `owo-fetch` may touch the network, with zero TCC permissions and pinned SHA-256 verification.
   - Zero `.unwrap()`, `.expect()`, or `panic!()` on untrusted input or I/O (`RULE-025`). Every `unsafe` block carries a `// SAFETY:` proof.
   - Zero shell/`eval`/command injection. Atomic `mktemp` writes inside owned `0700` dirs (never `/tmp`).
   - `ADR-0002` privacy gate: zero personal names, `/Users/<name>/`, `/Volumes/<name>/`, machine aliases, Tailscale IPs, or secret prefixes anywhere in the repo.
3. **Apple Silicon M-Series Macs Only (`aarch64-apple-darwin`, macOS 15/26+) + Max Performance:**
   - No `x86_64`, no Linux, no Windows, no Electron, no WebView shells.
   - Heterogeneous Apple Silicon architecture: CPU (`objc2-core-audio` AUHAL + `vDSP` + `earshot` VAD) + ANE (CoreML `MLProgram` Parakeet TDT) + Metal GPU (`CleanupBackend` → `owo-qwen3-metal` custom MSL + 120 Hz `CAMetalDisplayLink` `NSGlassEffectView` pill).
4. **Standalone First, Ecosystem Ready:**
   - **OwO Speak** works 100% standalone with zero dependency on `OwO Mux`, `OwO Hardware`, or `OwO Harness`.
   - Exposes a hardened, default-ON (opt-out via `[meetings] control_socket_enabled = false`), `getpeereid()`-authenticated local query & Service RPC socket (`~/Library/Application Support/owo/speak/control.sock`, `0600`) for `owo ui speak` and optional `OwO Mux` integration without ever touching plaintext files on disk.

## Canonical Product Identity

- **Product:** OwO Speak
- **App Bundle / ID:** `OwO Speak.app` / `dev.constdecimalserrno.owo-speak`
- **Sandboxed XPC Core:** `dev.constdecimalserrno.owo-speak.core` (`owo-core.xpc`, `app-sandbox = true`, zero network entitlements)
- **One-CLI Surfaces:** `owo speak <action>`, `owo mcp --service speak`, `owo ui speak` (via `owo` on `$PATH`)
- **Internal Bundle Helper / Downloader:** `OwO Speak.app/Contents/MacOS/owo-speak` (internal app-bundle helper, never installed on `$PATH`), `owo-fetch`
- **Config (Non-Secret):** `~/.config/owo/speak.toml` (`0600`; non-secret settings + optional `public_glossary` only)
- **Encrypted `.owoe` Vault:** `~/Library/Application Support/owo/speak/vault/{dictionary.owoe,snippets.owoe,transcripts/}` (`0700` dir, `0600` `owoe-v1` `AES-256-GCM` encrypted `*.owoe` & `index.enc` records; macOS Keychain `WhenUnlockedThisDeviceOnly` key; zero plaintext on disk)
- **Control Socket:** `~/Library/Application Support/owo/speak/control.sock` (`0600`, `getpeereid()` auth, default-ON for headless Speak per ADR-0003; opt-out via `[meetings] control_socket_enabled = false`)
- **Env Prefix:** `OWO_SPEAK_*`

## Verification Commands

- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets -- -D warnings -D clippy::let_underscore_must_use`
- `cargo test --workspace --locked`
- `./scripts/ci.sh` (runs fmt, clippy, tests, privacy gate, zero-network dependency check, and spec drift check)

## Ticket runbook

- **Deploy:** no deploy (local macOS application / binary; release packaging handled separately)
- **Merge deploys:** no
- **Deploy window / freeze:** none
- **Shared code & critical path:** `crates/owo-core` (domain/security primitives), `crates/owo-dictation` (7-layer anti-chatbot & prompt-injection guardrails), and `deny.toml` / `.github/workflows/` (zero-network & privacy gates)
- **Merge level:** Free rein (`OwO-Workshop/*`, per `RULE-013`)
- **Confirmed expected outages:** none
- **Step 13 human review:** standard (close via `ticket-close.sh` and flag `ready-for-human` for async review)

## Agent skills

### Issue tracker

Issues and specs live as GitHub issues on `OwO-Workshop/owo-speak`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role triage vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` + `docs/adr/`). See `docs/agents/domain.md`.
