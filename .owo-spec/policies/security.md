# Security-to-a-Fault Policy

Every repository in **The OwO Line** fails closed. Local developer tools sit on high-trust surfaces - PTYs, Unix sockets, SSH tunnels, shell action scripts, USB/HID bridges, and MCP servers - so every boundary is treated as hostile until validated.

---

## 1. Zero-Network OwO Core (Local-Only Connectivity Boundary)

Across **The OwO Line**, **no OwO product binary, daemon, XPC service, static web UI, or hardware firmware may initiate or accept network connections** - zero telemetry, zero update checks, zero cloud APIs, zero external CDN fetches.

- **Sole permitted exceptions:**
  1. **User-launched inner workloads:** Coding agents, shells, `gh`, or SSH sessions explicitly launched by the user *inside* an OwO terminal/PTY (`OwO Mux`). The OwO host app itself still initiates zero network connections.
  2. **Isolated one-shot offline fetchers:** Explicitly user-invoked, short-lived fetch utilities (such as `owo-fetch` in `OwO Speak`) that hold **zero TCC permissions** (no Microphone, Accessibility, Screen Recording, or user data access), verify committed **pinned SHA-256 digests** before atomic install, and support full **air-gap local import** so no user is forced onto the network.
- **OS-enforced zero-network sandboxing:** Sandboxed core XPC services (such as `owo-core.xpc` in `OwO Speak`) MUST set `com.apple.security.app-sandbox = true` with **zero network entitlements** (neither `com.apple.security.network.client` nor `com.apple.security.network.server`).
- **Build & dependency audits:** CI audits Cargo/Node/Swift dependency trees and app entitlements against accidental HTTP clients, socket listeners, or third-party telemetry SDKs.

---

## 2. Encrypt Sensitive Local Data at Rest

Sensitive user data persisted to disk (starting with `OwO Speak` meeting transcripts, personal dictionary/snippets, and any retained audio or sensitive local caches) MUST be encrypted at rest:

- **Authenticated encryption:** Encrypt records with **`AES-256-GCM`** or **`ChaCha20-Poly1305`** using a unique CSPRNG nonce per record and explicit Associated Authenticated Data (AAD binding schema version, record ID, and metadata) so tampering or record swapping fails closed.
- **Hardware-backed key storage:** Store encryption keys exclusively in the **macOS Keychain / Secure Enclave** with `kSecAttrAccessibleWhenUnlockedThisDeviceOnly` (zero iCloud Keychain sync, zero plaintext keys on disk, zero hardcoded fallback keys).
- **Memory zeroization & zero default audio retention:** Zeroize sensitive RAM buffers (raw PCM audio, decrypted transcript text, key bytes) explicitly on drop. Retain **zero raw meeting audio** on disk unless the user explicitly opts in - and encrypt any opted-in audio under the same Keychain/Secure Enclave key.
- **Cross-product access via authenticated IPC, never plaintext files:** When another OwO product needs sensitive data (for example, `OwO Mux`'s optional `Transcripts` tab reading `OwO Speak` transcripts), access MUST flow through an opt-in, `getpeereid()`-authenticated `0600` Unix domain socket (`control.sock`) rather than writing plaintext files to disk.

---

## 3. File, Directory & IPC Permissions

- **Directories:** All config, state, cache, socket, and staging directories (`~/.config/owo/`, `~/Library/Application Support/owo-mux/`, `$OWO_HOME/cache/`, staging temp dirs) are created with mode `0700`. Reject or fail closed if an existing private runtime/socket directory is group- or world-writable (`mode & 0o022 != 0`).
- **Files & sockets:** Unix domain sockets, state files, caches, and temp files are created with mode `0600` (set `umask(0o077)` before `bind()` / `mktemp` where applicable).
- **Local bindings only:** Local daemons, control servers, and MCP transports bind strictly to Unix domain sockets or `127.0.0.1` / `[::1]`. Never bind `0.0.0.0` or `::` by default.
- **Peer verification:** On macOS Unix domain sockets, verify the connecting peer's effective UID matches `geteuid()` via `getpeereid()` before processing privileged commands.
- **Fail-closed capability tiers:** Privileged capabilities (such as `owo-mux mcp` `orchestrate` or destructive firmware actions) are **disabled by default** and require explicit user opt-in.

---

## 4. Zero Shell Injection & Process Execution

- **No shells for subprocesses:** In Rust (`std::process::Command`), Swift (`Process`), and TypeScript (`execFile` / `spawn` with `shell: false`), invoke binaries directly with explicit argv arrays. Never build shell command strings from untrusted data.
- **Zero `eval` / `sh -c`:** Never pass untrusted arguments, filenames, branch names, commit messages, or IPC fields to `eval`, `sh -c`, `bash -c`, or `system()`.
- **Strict shell scripts:** Every shipped shell script starts with `set -euo pipefail`, stays compatible with macOS `/bin/bash` 3.2, double-quotes every variable expansion (`"$var"`), uses `--` before positional paths/flags (`rm -rf -- "$dir"`, `mv -- "$src" "$dst"`), and validates inputs against tight allowlists.
- **SSH command safety:** Any remote command dispatched over SSH validates host aliases against an explicit character allowlist (no leading `-` option injection, no control chars) and passes structured arguments safely without unquoted interpolation.

---

## 5. Input, Path & Symlink Validation

- **Validate at every boundary:** Bound and validate every external input - IPC frames, CLI flags, environment variables, TOML/JSON configs, USB CDC / WebSerial packets, Vial WebHID reports, MCP tool arguments, and URLs.
- **Strict size limits:** Enforce explicit maximum byte/frame lengths before allocating buffers or parsing JSON/TOML/serial payloads. Reject oversized or malformed frames with an error, never a panic.
- **Path traversal & symlink refusal:**
  - Reject NUL bytes, control characters, and `..` traversal components in untrusted paths and archive/sync targets.
  - Reject symlinks at sensitive destinations (socket dirs, config files, `.owo-spec/` sync targets, staging directories) instead of following them blindly.
  - Canonicalize resolved paths and verify they stay strictly inside their expected root directory before reading or writing.

---

## 6. Atomic Writes & Temporary Files

- **No predictable `/tmp` paths:** Never read or write fixed paths under `/tmp` (symlink/TOCTOU attack vector).
- **Owned staging directory:** Create temp files and staging directories with `mktemp` / `mktemp -d` inside an owned `0700` directory on the same filesystem as the destination (or `$RUNNER_TEMP` in CI).
- **Atomic swap:** Write temp files at `0600`, flush/sync critical state files, then atomically replace the target via `rename(2)` / `mv`. Always register cleanup handlers (`EXIT`/`INT`/`TERM` traps in shell; RAII drop guards in Rust) so interrupted runs leave no stale temp files.

---

## 7. Secrets & Environment Hygiene

- **Explicit allowlists:** When spawning agents, MCP servers, or helper commands, construct clean environments using explicit allowlists rather than inheriting arbitrary secrets or forwarding unrelated env vars across IPC boundaries.
- **Zero secret persistence or logging:** Never write API keys, tokens, cookies, or auth headers to logs, crash dumps, statusline caches (`usage.txt`), IPC frames, or artifacts.
- **No hardcoded credentials:** Reach local developer keys only via out-of-repo scoped scripts. Repositories contain zero tokens, keys, or private connection strings.

---

## 8. Language-Specific Safety Rules

### Rust (`owo-mux`, `owo-speak`, `owo-monitor`)
- Zero `.unwrap()`, `.expect()`, or `panic!()` on untrusted input or I/O (`RULE-025`). Propagate typed errors with context.
- Enforce `cargo clippy --all-targets -- -D warnings` in CI; lint against `unwrap_used` / `expect_used` on production crates where practical.
- Recover poisoned `Mutex` / `RwLock` locks explicitly or return errors rather than panicking.
- Confine `unsafe` strictly to audited FFI (Metal, IOKit, Mach, `libghostty-vt`) and benchmark-gated `aarch64` SIMD/asm kernels, each with a `// SAFETY:` block proving every invariant.

### Swift (`OwO Helper`)
- Zero force unwraps (`!`), `try!`, or implicitly unwrapped optionals on untrusted config, IPC, or HID/USB input.
- Validate `~/.config/owo/actions.json` strictly before executing any action; never execute arbitrary shell strings from untrusted sources without explicit user configuration and safe argument handling.
- Check macOS Accessibility and Input Monitoring permissions explicitly and fail closed with a clear status prompt when absent.

### TypeScript (`@owo-workshop/mcp`, `OwO Studio`)
- Enable `"strict": true` and `"noUncheckedIndexedAccess": true` in `tsconfig.json`.
- Validate all MCP tool inputs and WebSerial/WebHID responses with runtime schema validators before acting on them.
- Zero `eval`, `new Function`, `innerHTML`, or unsanitized HTML injection.

### Firmware (`ESP32-S3`, `RP2040`)
- Validate packet headers, lengths, and bounds on every USB CDC / HID frame; discard malformed packets without crashing or corrupting display/audio buffers.
- Gate factory-wipe, flash-erase, and bootloader-reset commands behind explicit confirmation/handshake sequences so stray serial noise cannot brick or wipe hardware.

---

## 9. Web & Local Artifact Hardening

- **Strict Content-Security-Policy** on `OwO Studio` and local HTML artifacts:
  ```text
  default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'none'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'
  ```
- **Zero third-party runtime fetches:** Self-host all scripts, styles, icons, and subsetted OFL webfonts (budget `< 30 kB` for fonts). No Google Fonts, analytics scripts, or remote CDNs.
- **No silent telemetry:** WebSerial and WebHID permissions are requested only on explicit user click.

---

## 10. Supply Chain, CI Gates & Privacy (`ADR-0002`)

Every repository in `OwO-Workshop/*` must enforce these CI gates on pull requests and `main`:

| Gate | Requirement |
|---|---|
| **Dependency lockfiles** | `Cargo.lock` / `package-lock.json` / `pnpm-lock.yaml` committed; builds and tests run `--locked` / `--frozen-lockfile`. |
| **Static analysis & SAST** | GitHub CodeQL enabled for supported languages (Rust, Swift, JS/TS, Actions) plus language linters (`clippy -D warnings`, `tsc --noEmit`, `bash -n`). |
| **Dependency audit** | `cargo audit` (and/or `cargo deny`) for Rust; `npm audit --omit=dev` for Node/TS; fail on high/critical unpatched advisories. |
| **Minimal workflow permissions** | Every GitHub Actions workflow sets explicit least-privilege `permissions:` (default `contents: read`). Never interpolate untrusted PR titles/bodies/branches into `run:` blocks. |
| **Spec drift check** | Calls `OwO-Workshop/.github/.github/workflows/check-owo-spec.yml@main` so `.owo-spec/` stays synced with `OwO-Workshop/owo-spec`. |
| **Zero personal leaks (`ADR-0002`)** | Public repos strictly use `constdecimalserrno` / `OwO-Workshop` identity. CI rejects absolute local user/volume paths (`/Users/<name>/`, `/Volumes/<name>/`), Tailscale CGNAT IPs (`100.64.0.0/10`), and private key/token prefixes (`BEGIN .* PRIVATE KEY`, `ghp_`, `gho_`, `sk-ant-`, `sk-proj-`). |
