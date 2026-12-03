# The OwO Line - Master Charter

This charter is the single enforceable specification for every repository under [`OwO-Workshop`](https://github.com/OwO-Workshop) (**The OwO Line**). All product definitions, system design documents ([`products/`](products/README.md)), security and Apple Silicon policies ([`policies/`](policies/)), design tokens ([`tokens/`](tokens/)), and governance templates ([`templates/`](templates/)) live here in `OwO-Workshop/owo-spec` as the master guiding principles. Product repos inherit these files into `.owo-spec/` via `scripts/sync-spec.sh` and verify zero drift in CI, while we dogfood `OwO-Workshop/owo-harness` to build every repository.

If a local repo doc or convenience shortcut conflicts with this charter, this charter wins.

---

## 1. The Four Non-Negotiable Pillars

### Pillar 1 - Free & Open Source Forever
- **Zero telemetry, zero analytics, zero phone-home.** No crash reporters, usage pings, update nagware, license checks, or silent background requests.
- **Zero SaaS or account walls.** Every tool runs locally on your machine with no login, cloud backend, or paid tier.
- **Clean-room open licensing.** OSI-approved software licenses (`Apache-2.0` or `MIT`), `CERN-OHL-P-2.0` for open hardware designs, self-hosted `OFL-1.1` webfonts, and explicit GPLv2 source notices for any distributed QMK/Vial `.uf2` firmware. Zero proprietary blobs, fonts, or sprites.
- **No CLA (Inbound = Outbound).** Contributors keep their copyright and license patches under the repository's existing open license (optional DCO `Signed-off-by` supported). Unilateral closed-source relicensing is off the table.
- **Zero vendor or agent lock-in.** Every tool works with any CLI or MCP coding agent - Claude Code, Codex, Antigravity, OpenCode, Goose, Aider, or plain shell scripts. Agent-specific hooks stay optional adapters, never hard requirements.

### Pillar 2 - Security-Focused to a Fault (Fail Closed)
Every default fails closed. Convenience never overrides isolation or input validation.
- **Zero-Network OwO Core (Local-Only Connectivity Boundary):** Across the entire OwO Line, NO OwO product binary, daemon, XPC service, web UI, or hardware firmware may initiate or accept network connections (zero telemetry, zero update checks, zero cloud APIs, zero external CDN fetches). The **sole exception** is user-launched coding agents, shells, or SSH sessions running *inside* an OwO terminal/PTY - plus isolated, explicitly user-invoked one-shot offline model/asset fetchers (such as `owo-fetch`) that hold zero TCC permissions, verify pinned SHA-256 digests, and support full air-gap local import. Sandboxed core processes enforce zero network entitlements (`app-sandbox = true`, no `network.client` / `network.server`), and builds are audited against accidental HTTP/network dependencies.
- **Encrypt Sensitive Local Data at Rest:** Sensitive user data persisted on disk (starting with `OwO Speak` transcripts, personal dictionary/snippets, and any retained audio or sensitive caches) MUST be encrypted at rest with authenticated encryption (`AES-256-GCM` or `ChaCha20-Poly1305` with unique per-record nonces and Associated Authenticated Data). Keys live exclusively in the macOS Keychain / Secure Enclave (`kSecAttrAccessibleWhenUnlockedThisDeviceOnly`, zero iCloud sync, zero plaintext keys on disk), sensitive RAM buffers are zeroized on drop, and zero raw meeting audio is retained unless explicitly opted-in (and encrypted). Cross-product access (such as `OwO Mux`'s optional `Transcripts` tab reading `OwO Speak` transcripts) MUST go through an opt-in, `getpeereid()`-authenticated `0600` Unix socket (`control.sock`) rather than leaving plaintext files on disk.
- **Strict permissions & local-only IPC:** `0700` on config, state, cache, and socket directories; `0600` on sockets, caches, and state files. Local daemons bind strictly to Unix domain sockets or `127.0.0.1` - never `0.0.0.0`.
- **Zero injection & strict validation:** Never pass untrusted input to `eval`, `sh -c`, or shell interpolation. Validate and bound every untrusted input (IPC frames, CLI args, env vars, config files, serial/USB/HID packets, URLs, paths). Reject path traversal (`..`) and symlink escapes.
- **Safe atomic writes:** Write via `mktemp` (`0600`/`0700`) inside an owned directory on the same filesystem, then rename atomically. Never use predictable `/tmp` paths.
- **Explicit secrets hygiene:** Allowlist environment variables passed to child processes and MCP servers. Never log, persist, or forward tokens, API keys, or unrelated env vars across IPC, statuslines, or crash output.
- **Memory & error safety:** Handle every error with context. Zero `.unwrap()` or `.expect()` on untrusted input in Rust (`RULE-025`), zero force unwraps in Swift, strict TypeScript + schema validation, and zero bare `except:` in Python.
- **Supply-chain, web & privacy gates:** Lockfiles committed, CodeQL + dependency audits in CI, strict Content-Security-Policy with zero third-party runtime fetches on web surfaces (`OwO Studio`), and `ADR-0002` zero personal/machine leaks (strictly `constdecimalserrno` / `OwO-Workshop` public identity).

See [policies/security.md](policies/security.md) for the concrete checklist and CI gate rules.

### Pillar 3 - Apple Silicon M-Series Macs Only (`aarch64-apple-darwin`) + Max Performance
We trade broad OS portability for native speed, battery life, and zero abstraction tax.
- **Host platform:** Apple Silicon M-series Macs (`M1`, `M2`, `M3`, `M4+`) running macOS (`aarch64-apple-darwin`) only. Intel (`x86_64`), universal fat binaries, and Linux/Windows host shims are explicitly out of scope for now.
- **Hardware-native execution:** Build directly on Metal / GPUI rendering, Apple Unified Memory zero-copy paths, CoreML / Apple Neural Engine (ANE) for local inference, and native IOKit / Mach / `IOReport` / AppleSMC telemetry.
- **Benchmark-gated low-level optimization:** Safe idiomatic Rust comes first. `aarch64` NEON, AMX/Accelerate, or inline assembly (`core::arch::asm!`) is encouraged where hot paths benefit - strictly gated on a committed microbenchmark proving a clear speedup plus a safe Rust reference implementation and equivalence tests.

See [policies/apple-silicon-performance.md](policies/apple-silicon-performance.md) for compiler flags, frame budgets, and the assembly/SIMD gate.

### Pillar 4 - Dogfooding via `OwO Harness`
We build every repository in The OwO Line using [`OwO-Workshop/owo-harness`](https://github.com/OwO-Workshop/owo-harness) (Layer 0):
- Test-first development (TDD) on every behavioral change and bug fix.
- Clean-slate discipline: triage, work, or close open issues and PRs before piling on new work.
- One agent per git worktree, ticket-driven branches, automated review, and evidence-backed completion reports.
- Whenever a workflow rule or tool hurts while building `owo-mux`, `owo-hardware`, or `owo-spec`, fix it in `owo-harness` first.

---

## 2. Target Platform Matrix (Host vs MCU Boundary)

| Surface | Repositories / Artifacts | Supported Target | Explicitly Out of Scope |
|---|---|---|---|
| **Host apps & daemons** | `owo-mux` (`OwO Mux.app`, `owo-mux`), `owo-speak` (`OwO Speak.app`, `owo-core.xpc`, `owo-fetch`, `owo-speak`), `owo-hardware` (`OwO Helper.app`, `@owo-workshop/mcp`), `owo-harness` (`owo-monitor`, CLI tools) | `aarch64-apple-darwin` (Apple Silicon M1-M4+ macOS; `owo-speak` macOS 15/26+) | `x86_64-apple-darwin`, Universal `lipo` binaries, Linux/Windows host builds |
| **Static web configurator** | `owo-hardware` (`OwO Studio`) | Self-hosted static web app (Chromium WebSerial / WebHID) | Cloud backends, CDNs, third-party runtime fetches |
| **Desk companion MCU** | `owo-hardware` (`OwO Terminal` S1-Audio firmware) | `ESP32-S3` (AMOLED + I2S audio + SK6812MINI-E RGB + USB CDC) | Closed-source wireless/cloud stacks |
| **Macro keypad MCU** | `owo-hardware` (`OwO Pad` firmware) | `RP2040` (QMK / Vial open-source firmware, GPLv2 source notice) | Proprietary keymap clouds |

---

## 3. Repository Stack

| Layer | Repository | Public Product(s) | License |
|---|---|---|---|
| **Common Hub** | `OwO-Workshop/owo-spec` | **OwO Spec** (master charter, policies, [product catalog & design docs](products/README.md), Brand Kit, tokens, sprites, governance templates) | Apache-2.0 |
| **Layer 0** | `OwO-Workshop/owo-harness` | **OwO Harness**, **OwO Monitor** | MIT |
| **Layer 1** | `OwO-Workshop/owo-mux` | **OwO Mux**, **OwO Buddy** | Apache-2.0 |
| **Layer 1** | `OwO-Workshop/owo-speak` | **OwO Speak** | Apache-2.0 |
| **Layer 2** | `OwO-Workshop/owo-hardware` | **OwO Terminal**, **OwO Pad**, **OwO Studio**, **OwO Helper** | Apache-2.0 + CERN-OHL-P-2.0 (+ GPLv2 QMK notice) |
| **Distribution** | `OwO-Workshop/homebrew-tap` | Homebrew formulae & casks (`aarch64-apple-darwin` only) | MIT |
| **Org Automation** | `OwO-Workshop/.github` | Org profile, community health defaults, reusable drift-check CI | MIT |

---

## 4. Propagation & Drift Contract

1. **Single source of truth:** Canonical charter, policies, [product catalog & design docs](products/README.md), design tokens, and governance templates live exclusively in `OwO-Workshop/owo-spec`. Never edit synced copies under `<repo>/.owo-spec/` by hand.
2. **Synced payload:** `scripts/sync-spec.sh` mirrors `CHARTER.md`, `policies/`, `products/`, `tokens/`, `templates/`, and a `SPEC_VERSION` commit pin into `<target-repo>/.owo-spec/`.
3. **Automated propagation:** Changes to synced paths on `OwO-Workshop/owo-spec` `main` trigger `.github/workflows/propagate-spec.yml`, which opens clean sync PRs across downstream repositories.
4. **CI drift enforcement:** Every product repository calls the reusable workflow `OwO-Workshop/.github/.github/workflows/check-owo-spec.yml@main` on pull requests and `main` pushes. Any hand-edit or stale pin fails CI with an exact unified diff.
5. **Local verification:** Contributors and agents can check or refresh a local checkout at any time:
   ```bash
   bash /path/to/owo-spec/scripts/sync-spec.sh --check --target /path/to/repo
   bash /path/to/owo-spec/scripts/sync-spec.sh --target /path/to/repo
   ```
