# The OwO Line - Product Catalog & System Architecture

This directory is the canonical **Product Catalog and Design Document Hub** for every product in **The OwO Line** (`OwO-Workshop`). Every repository, architecture review, and coding agent relies back on `OwO-Workshop/owo-spec` as the master guiding principles, design contracts, visual tokens, and security/performance invariants.

We dogfood [`OwO-Workshop/owo-harness`](https://github.com/OwO-Workshop/owo-harness) (Layer 0) to build every repository in the line, and we keep `CHARTER.md`, `policies/`, `products/`, `tokens/`, and `templates/` mirrored into each product repo's `.owo-spec/` folder with automated zero-drift CI.

> **Core promise:** Works with any CLI or MCP coding agent - Claude Code, Codex, Antigravity, OpenCode, Goose, Aider, or plain shell scripts. Free and open source forever, zero telemetry, zero vendor lock-in, fail-closed security, and Apple Silicon M-series native performance.

---

## 1. Complete Product Index (10 Products Across 5 Core Repositories)

| Layer | Product | Repository / Path | Role | Platform Target | License | Design Doc |
|---|---|---|---|---|---|---|
| **Hub** | **OwO Spec** | `OwO-Workshop/owo-spec` | Master charter, security & Apple Silicon policies, Brand Kit, design tokens, legal templates, and canonical product design docs | Docs / Shell (`sync-spec.sh`) | Apache-2.0 | [CHARTER.md](../CHARTER.md) · [README.md](../README.md) |
| **Layer 0** | **OwO Harness** | `OwO-Workshop/owo-harness` | Dogfooded pull-only workflow engine: rules (`AGENTS.md`), guides (`programming`, `voice`, `extensions`), skills (`ticket-runbook`, audits, fuzzing), macros, artifact opener, and browser control panel | macOS (`aarch64-apple-darwin`) + portable shell/Markdown | MIT | [owo-harness.md](owo-harness.md) |
| **Layer 0** | **OwO Monitor** | `OwO-Workshop/owo-harness` (`tools/monitor/`) | Native Apple Silicon Rust TUI dashboard for CPU/RAM/disk/project size, active agent sessions, per-process network, keep-awake, and plan usage gauges + `statusline.py` | `aarch64-apple-darwin` (Rust CLI/TUI) | MIT | [owo-harness.md](owo-harness.md#part-2-owo-monitor) |
| **Layer 1** | **OwO Mux** | `OwO-Workshop/owo-mux` | Native Apple Silicon Rust/GPUI Metal desktop cockpit for running parallel local PTY and remote SSH (`tmux -CC`) coding agent sessions with Tickets, Artifacts, and fail-closed MCP | `aarch64-apple-darwin` (`OwO Mux.app`, `owo-mux`) | Apache-2.0 | [owo-mux.md](owo-mux.md) |
| **Layer 1** | **OwO Buddy** | `OwO-Workshop/owo-mux` + `owo-spec/assets/owo-buddies/` | Clean-room 2-color pixel companion kit (`IconPackId::OwOStandard`, 8 Pincer-family critters on `16x16` logical grid @4x `64x64` Retina, 4 poses x 8 frames, Figma master) | GPUI Metal sprites + SVG/PNG kit | Apache-2.0 | [owo-mux.md](owo-mux.md#part-2-owo-buddy) |
| **Layer 1** | **OwO Speak** | `OwO-Workshop/owo-speak` | Native Apple Silicon zero-network 3-fabric local dictation (`Fn` / Talk key, 120 Hz Metal `o w o` pill) and encrypted dual-stream raw meeting transcription (`Me` AUHAL + `Others` Core Audio Process Taps) | `aarch64-apple-darwin` macOS 15/26+ (`OwO Speak.app`, `owo-core.xpc`, `owo-fetch`, `owo-speak`) | Apache-2.0 | [owo-speak.md](owo-speak.md) |
| **Layer 2** | **OwO Terminal** | `OwO-Workshop/owo-hardware` (`hardware/`, `firmware/`, `host/mcp/`) | CNC 6061 aluminum + satin-brass desk companion (`S1-Audio V3`) with `2.41"` `600x450` AMOLED, rear `300 Hz` Foley micro-speaker, coplanar RGB rim, 4-port USB 2.0 hub, and open COBS+CRC16 Wire Protocol v1 + Mini MCP server | `ESP32-S3-WROOM-1-N16R8` MCU + `aarch64-apple-darwin` host MCP | Apache-2.0 (sw/fw) + CERN-OHL-P-2.0 (hw) | [owo-hardware.md](owo-hardware.md#part-1-owo-terminal-s1-audio-v3) |
| **Layer 2** | **OwO Pad** | `OwO-Workshop/owo-hardware` (`hardware/`, `firmware/owo-pad/`) | Detachable CNC aluminum/brass `2x1` smooth-top 3-key MX hot-swap keypad that snaps magnetically onto OwO Terminal's 5-pin pogo dock or runs standalone over rear USB-C | `RP2040` MCU (QMK + Vial WebHID) | Apache-2.0 (core) + CERN-OHL-P-2.0 (hw) + GPLv2 QMK `.uf2` notice | [owo-hardware.md](owo-hardware.md#part-2-owo-pad) |
| **Layer 2** | **OwO Studio** | `OwO-Workshop/owo-hardware` (`host/web/`) | Zero-install static web configurator (GitHub Pages) with WebSerial (Terminal), Vial WebHID (Pad), `esptool-js` recovery flasher, and 60 FPS Three.js 3D Digital Twin (self-hosted fonts, strict CSP) | Chromium static web app (zero backend) | Apache-2.0 | [owo-hardware.md](owo-hardware.md#part-3-owo-studio) |
| **Layer 2** | **OwO Helper** | `OwO-Workshop/owo-hardware` (`host/helper-macos/`) | Native Apple Silicon macOS menu-bar hotkey bridge (`OwO Helper.app`) turning OwO Pad or Wooting UwU keys into one-hand Hop + Macro controls targeting `owo-mux` first, then iTerm2/Ghostty | `aarch64-apple-darwin` (Swift/AppKit/Carbon) | Apache-2.0 | [owo-hardware.md](owo-hardware.md#part-4-owo-helper) |

Supporting org repositories:
- **`OwO-Workshop/homebrew-tap`** (MIT): Distribution tap shipping Apple Silicon (`aarch64-apple-darwin`) casks (`owo-mux`, `owo-speak`, `owo-helper`), formulae (`owo-monitor`), and an optional safe meta-formula that never silently edits agent configs.
- **`OwO-Workshop/.github`** (MIT): Org profile, community health defaults, and reusable `check-owo-spec.yml` CI drift enforcement.

---

## 2. How Everything Fits Together (System Architecture & Trust Boundaries)

Every product in The OwO Line works standalone with zero lock-in, and upgrades cleanly over narrow, audited interfaces when paired.

```mermaid
flowchart LR
    subgraph HUB["Master Contract Hub (OwO-Workshop/owo-spec)"]
        SPEC["OwO Spec\nCHARTER + policies/ + products/\ntokens/ + templates/ + assets/"]
    end

    subgraph ZONE_A["Trust Zone A: Mutable User Workspace ($OWO_HOME / ~/.owo, mode 0700)"]
        HARNESS["OwO Harness (Layer 0, MIT)\nrules/AGENTS.md + guides/ + skills/\nmacros + artifact.sh + control-panel"]
        MONITOR["OwO Monitor (Layer 0, MIT)\nowo-monitor TUI + statusline.py\nreads/writes cache/usage.txt"]
        STATE["Machine-Local State (out of git)\ncredentials/ + secret-access/\nextensions/ + machine.env"]
    end

    subgraph ZONE_B["Trust Zone B: Signed Zero-Network Apple Silicon Host Apps (aarch64-apple-darwin)"]
        MUX["OwO Mux.app + OwO Buddy (Layer 1, Apache-2.0)\nGPUI Metal + libghostty-vt + PTY/SSH tmux -CC\n0600 control.sock + fail-closed MCP"]
        SPEAK["OwO Speak.app + owo-core.xpc (Layer 1, Apache-2.0)\nZero-network sandbox XPC · CPU/ANE/Metal GPU\nEncrypted transcripts (Keychain/SE) · zero-TCC owo-fetch"]
        HELPER["OwO Helper.app (Layer 2, Apache-2.0)\nSwift menu-bar hotkey bridge\nF13 Hop + F16-F18 Macros"]
        MCP["@owo-workshop/mcp (Layer 2, Apache-2.0)\nowo-terminal-mcp stdio bridge"]
    end

    subgraph ZONE_C["Trust Zone C: Zero-Install Static Browser (Strict CSP)"]
        STUDIO["OwO Studio (Layer 2, Apache-2.0)\nGitHub Pages static app\nWebSerial + Vial WebHID + 3D Twin"]
    end

    subgraph ZONE_D["Trust Zone D: Open Desk Hardware MCUs (CERN-OHL-P-2.0 + Apache-2.0)"]
        TERM["OwO Terminal S1-Audio V3\nESP32-S3 + 2.41 AMOLED + 300 Hz Audio\n6x RGB + 4-port USB 2.0 Hub"]
        PAD["OwO Pad (2x1 3-Key)\nRP2040 QMK/Vial + MX Hot-Swap\n5-pin Magnetic Pogo / USB-C"]
    end

    SPEC -. "sync-spec.sh -> .owo-spec/ (zero drift CI)" .-> HARNESS
    SPEC -. "sync-spec.sh -> .owo-spec/ (zero drift CI)" .-> MUX
    SPEC -. "sync-spec.sh -> .owo-spec/ (zero drift CI)" .-> SPEAK
    SPEC -. "sync-spec.sh -> .owo-spec/ (zero drift CI)" .-> TERM

    HARNESS -- "allowlisted 0600 ctl IPC\n(sessions create / artifact open)" --> MUX
    MONITOR -. "read-only 6-col TSV\n(cache/usage.txt)" .-> MUX
    HARNESS -. "dogfooding loop builds\nevery OwO repo" .-> SPEC

    SPEAK -. "opt-in 0600 control.sock (getpeereid)\nTranscripts tab (zero plaintext on disk)" .-> MUX
    HELPER -- "Hop: owo-mux ctl first\n(fallback: iTerm2/Ghostty)" --> MUX
    MUX -. "opt-in [terminal_bridge]\nUSB CDC Wire v1" .-> TERM
    MCP -- "USB CDC Wire v1\n(COBS + CRC16, VID 0x303A)" --> TERM
    STUDIO -- "WebSerial (Port 2) +\nesptool-js (Port 3)" --> TERM
    STUDIO -- "Vial WebHID\n(keymaps + RGB sync)" --> PAD
    PAD -- "5-pin Magnetic Pogo\n(resistive POGO_DOCK_ID)" --> TERM
    PAD -- "USB HID (F13 / F16-F18 /\nRight Ctrl / Return)" --> HELPER
    PAD -. "Talk key (KC_RCTL / Fn)\nlocal dictation trigger" .-> SPEAK
```

### Trust Boundary Rules

1. **Zero-Network OwO Core (All Zones):**
   - No OwO product binary, daemon, XPC service (`owo-core.xpc` enforces `app-sandbox = true` with zero network entitlements), static web UI, or hardware firmware may initiate or accept network connections.
   - The sole exceptions are (a) user-launched coding agents, shells, or SSH sessions inside an OwO terminal/PTY, and (b) isolated, explicitly user-invoked one-shot offline model/asset fetchers (`owo-fetch`) holding zero TCC permissions, verifying pinned SHA-256 digests, and supporting full air-gap local import.
2. **Encrypt Sensitive Local Data at Rest (Zone B & Local Stores):**
   - Sensitive persisted user data (`OwO Speak` transcripts, dictionary/snippets, any opt-in retained audio) is encrypted at rest (`AES-256-GCM` or `ChaCha20-Poly1305` with unique per-record nonces and AAD) with keys stored exclusively in macOS Keychain / Secure Enclave (`kSecAttrAccessibleWhenUnlockedThisDeviceOnly`, zero iCloud sync, zero plaintext keys on disk) and RAM zeroized on drop.
   - Cross-product transcript access (`OwO Mux` optional `Transcripts` tab <- `OwO Speak`) flows strictly through an opt-in, `getpeereid()`-authenticated `0600` Unix socket (`~/Library/Application Support/owo-speak/control.sock`), never plaintext files on disk.
3. **Zone A (`$OWO_HOME`, user-mutable) never merges into Zone B (signed `.app` bundles):**
   - `OwO Mux.app` and `OwO Speak.app` are Developer-ID-signed, Apple-notarized native bundles. `OwO Harness` is a `0.16 MiB` pull-only git clone (`$OWO_HOME/harness/`) iterated daily via `git pull`.
   - `OwO Mux` never auto-executes hooks from `$OWO_HOME/extensions/`, never sources `$OWO_HOME/machine.env` with a shell, never reads `$OWO_HOME/credentials/` or `secret-access/`, and never silently modifies agent configs (`~/.claude`, `~/.codex`, `~/.gemini`).
   - Allowed Zone A <-> Zone B crossings are strictly scoped: (a) allowlisted `0600` Unix socket `ctl/call` commands from Harness scripts to Mux, (b) passive read-only `stat()` and TSV parsing of `$OWO_HOME/cache/usage.txt`, and (c) passive `TERM_PROGRAM="OwOMux"` and `ArtifactStreamScanner` discovery.
4. **Zone B (Host) <-> Zone D (MCU) is strictly framed and bounded:**
   - All OwO Terminal runtime traffic runs over native USB CDC (`VID 0x303A`, Hub Port 2) with canonical COBS framing, `CRC-16/CCITT-FALSE`, and a `4096`-byte raw frame cap. Firmware never hosts an HTTP server or captive portal, and destructive commands (`system.factory_wipe`) require an explicit confirmation token (`FACTORY_WIPE`).
   - Hub Port 3 (`CP2102N`, `VID 0x10C4`) is strictly isolated for flashing/recovery so runtime auto-discovery never resets the MCU.
   - Hub Port 4 (`Mill-Max 829` magnetic pogo dock) stays at `0.00 V` until firmware verifies OwO Pad's resistive `10 kΩ` `POGO_DOCK_ID` inside the `1.35-1.95 V` ADC window (`ADR-0012`).
5. **Zone C (`OwO Studio`) has zero backend and zero third-party runtime fetches:**
   - Static files only, strict Content-Security-Policy (`connect-src 'none'`), self-hosted subsetted OFL webfonts (`< 30 kB`), and WebSerial / WebHID access requested solely on explicit user click.

---

## 3. Ownership & Governance Matrix

**Guiding rule:** Product definitions, architecture contracts, security/performance policies, visual tokens, and legal templates live in `OwO-Workshop/owo-spec`. Implementation code, tests, hardware CAD/ECAD, and releases live in their dedicated product repos. Every repo is built by dogfooding `OwO-Workshop/owo-harness`.

| Concern | Single Source of Truth | Enforced By |
|---|---|---|
| **Four Locked Pillars & Target Matrix** | `owo-spec/CHARTER.md` | `.owo-spec/` zero-drift CI (`check-owo-spec.yml`) |
| **Security-to-a-Fault Invariants** | `owo-spec/policies/security.md` | CodeQL, `clippy -D warnings`, `cargo audit`, `npm audit`, `ADR-0002` privacy gate |
| **Apple Silicon Performance & SIMD/ASM Gate** | `owo-spec/policies/apple-silicon-performance.md` | `macos-15` CI, `-C target-cpu=apple-m1`, committed microbenchmarks + scalar equivalence tests |
| **Product Catalog & Design Docs** | `owo-spec/products/` (`README.md`, `owo-harness.md`, `owo-mux.md`, `owo-speak.md`, `owo-hardware.md`) | Synced into every repo's `.owo-spec/products/` via `scripts/sync-spec.sh` |
| **Color, State, Typography & Buddy Tokens** | `owo-spec/tokens/tokens.json`, `tokens.css`, `BRAND-KIT.md`, `assets/owo-buddies/` | Automated 2-color sprite invariant test & token parity checks |
| **Legal & Governance Templates** | `owo-spec/templates/` (Apache-2.0, MIT, No-CLA `CONTRIBUTING.md`, `SECURITY.md`, `TRADEMARK.md`) | Verbatim byte-equality check in CI |
| **Day-to-Day Engineering Workflow (Dogfooding)** | `OwO-Workshop/owo-harness` (`rules/AGENTS.md`, `skills/ticket-runbook/`, `guides/`) | TDD (`RULE-030`), 1 agent per worktree (`RULE-034`), clean-slate audits (`RULE-018`) |

---

## 4. Shared Technical Identity & Cross-Product Seams

| Seam | Canonical Contract | Producers | Consumers |
|---|---|---|---|
| **Harness root** | `$OWO_HOME` (`$OWO_HOME` -> `~/.owo` -> `~/context` fallback -> `~/.owo`) | `owo-harness/tools/lib/owo-home.sh` | `owo-harness`, `owo-monitor`, `statusline.py`, `owo-mux` (read-only) |
| **Usage telemetry TSV** | `$OWO_HOME/cache/usage.txt` (`epoch\t5h%\t5h_reset\t7d%\t7d_reset\tpace`) | `statusline.py` | `owo-monitor`, `owo-mux` (optional read-only pill) |
| **Mux control IPC** | `~/Library/Application Support/owo-mux/control.sock` (`0700` dir / `0600` socket) | `OwO Mux.app` | `owo-mux ctl`, `owo-mux mcp`, `OwO Helper.app`, `owo-harness` macros/artifacts |
| **Speak transcripts IPC** | `~/Library/Application Support/owo-speak/control.sock` (`0700` dir / `0600` socket, `getpeereid()`, opt-in) | `OwO Speak.app` / `owo-core.xpc` | `OwO Mux.app` (optional `Transcripts` tab; zero plaintext transcripts on disk) |
| **Mux config & hooks** | `~/.config/owo/mux.toml` + per-repo `.owo-mux/setup.sh` | User / Repo | `OwO Mux.app` |
| **Helper actions config** | `~/.config/owo/actions.json` (auto-migrates `~/.config/uwu/actions.json`) | User / `OwO Helper.app` | `OwO Helper.app` |
| **Terminal Wire Protocol** | COBS + `CRC-16/CCITT-FALSE` (`v1`, max `4096` B raw, USB CDC `VID 0x303A`) | `OwO Terminal` (`ESP32-S3`) | `@owo-workshop/protocol`, `@owo-workshop/mcp`, `OwO Studio`, `OwO Mux` (opt-in bridge) |
| **6-State Vocabulary** | `idle` (`#7C5CFF`), `thinking` (`#39C5CF`), `working` (`#E3B341`), `happy` (`#56D364`), `alert` (`#FF6A5C`), `sleeping` (`#282A5C`) | `owo-spec/tokens/tokens.json` | Every product (AMOLED, RGB rim, Mux sidebar, Buddy poses, Monitor gauges, Studio 3D twin) |

---

## 5. Product Design Documents

Read the detailed design document for each product family:

1. [**OwO Harness & OwO Monitor**](owo-harness.md) - Layer 0 dogfooded rules, skills, tools, browser control panel, `$OWO_HOME` contract, and native Apple Silicon TUI telemetry dashboard.
2. [**OwO Mux & OwO Buddy**](owo-mux.md) - Layer 1 native Apple Silicon Rust/GPUI Metal desktop multiplexer, `libghostty-vt`, remote SSH `tmux -CC`, fail-closed MCP/control socket, and 2-color Pincer-family sprite kit.
3. [**OwO Speak**](owo-speak.md) - Layer 1 native Apple Silicon (macOS 15/26+) zero-network 3-fabric local dictation (`Fn` / Talk key, 120 Hz Metal pill) and encrypted dual-stream raw meeting transcription (`Me` / `Others`, Keychain/Secure Enclave keys, opt-in `control.sock`).
4. [**OwO Hardware (Terminal, Pad, Studio & Helper)**](owo-hardware.md) - Layer 2 CNC aluminum/brass `S1-Audio V3` AMOLED/audio desk companion, magnetic `2x1` hot-swap keypad, zero-install static 3D web configurator, MCP server, and native macOS hotkey bridge.
