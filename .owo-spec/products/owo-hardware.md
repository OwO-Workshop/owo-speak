# Product Design Document: OwO Hardware (Terminal, Pad, Studio & Helper)

**OwO Terminal**, **OwO Pad**, **OwO Studio**, and **OwO Helper** form **Layer 2** of **The OwO Line** (`OwO-Workshop/owo-hardware`). Together they deliver physical desk presence, tactile one-hand input, zero-install browser configuration, and native Apple Silicon macOS hotkey routing - while strictly preserving the **Host (`aarch64-apple-darwin`) vs MCU (`ESP32-S3` / `RP2040`)** boundary.

---

## 1. Product Description

### OwO Terminal (`S1-Audio V3`)
An open-source CNC bead-blasted matte-black 6061 aluminum and satin-brass desktop AI companion (`78.0 x 67.0 x 50.0 mm`). It houses a flush `2.41"` `600x450` 4:3 AMOLED on a `35.0°` ramp, a factory-sealed rear-firing `300 Hz` micro-speaker behind a CNC micro-dot grille, a coplanar `Z = 4.5-6.7 mm` smoky polycarbonate Ambient RGB rim, an integrated 4-port USB 2.0 hub, and an `ESP32-S3` MCU speaking an open USB CDC Wire Protocol v1 plus an agent-agnostic Mini MCP server (`@owo-workshop/mcp`). Zero exterior buttons, dials, tally LEDs, touchscreens, or wall power bricks.

### OwO Pad
A matching CNC aluminum and satin-brass `2x1` smooth-top 3-key hot-swap mechanical keypad (`78.0 x 40.0 x 20.0 mm`) running `RP2040` + QMK/Vial WebHID. It snaps flush onto the front of OwO Terminal via a zero-cable 5-pin magnetic pogo dock (forming a `78.0 x 107.0 x 50.0 mm` monolith with a continuous coplanar RGB light bar) or detaches anywhere on the desk over its own rear USB-C port.

### OwO Studio
A zero-install static web configurator (`host/web/`, hosted on GitHub Pages) modeled on Wooting's browser workflow. It pairs Chromium WebSerial (OwO Terminal avatars, Status Cards, Foley clips, RGB, `esptool-js` flashing, 1-click Factory Wipe), Vial WebHID (OwO Pad keymaps, layers, macros, coplanar RGB sync), and a live 60 FPS Three.js 3D Digital Twin with offline preview mode - with zero backend, zero third-party runtime fetches, and a strict CSP.

### OwO Helper
An optional, lightweight native Apple Silicon macOS menu-bar app (`OwO Helper.app`, `host/helper-macos/`, absorbed from `3-key-claude`) that handles what a browser cannot (`ADR-0013`): OS-level global hotkeys (`F13` Hop, `F16`-`F18` Macros) turning an **OwO Pad** or **Wooting UwU** into a one-hand agent remote ("talk, hop, confirm").

### Who It Is For
- Developers who want ambient visual/audio agent status on their desk, tactile 3-key dictation/hop/confirm control, and open-source hardware they can inspect, flash, re-key, or fabricate themselves (`$113.43` Terminal / `$44.36` Pad @ qty 10-25; `$86.50` / `$30.72` @ qty 100).

### What It Is NOT
- **Not a cloud IoT gadget:** No companion cloud account, no phone-home, no on-device HTTP server or Wi-Fi captive portal (`ADR-0004`). Optional Wi-Fi stays off unless explicitly configured.
- **Not a closed hardware configurator app:** `OwO Studio` (static web) is the sole hardware configurator; `OwO Helper` strictly handles OS-level macOS hotkeys and local actions (`ADR-0013`).
- **Not locked to Claude Code or Wooting:** Works with any MCP/CLI agent, pairs natively with OwO Pad, and keeps Hub Port 1 rear USB-C 100% compatible with Wooting UwU Stealth or any USB-C peripheral.

---

## 2. Canonical Identity

| Surface | OwO Terminal | OwO Pad | OwO Studio | OwO Helper |
|---|---|---|---|---|
| **GitHub Repo & Path** | `OwO-Workshop/owo-hardware` (`hardware/`, `firmware/`, `host/protocol/`, `host/mcp/`) | `OwO-Workshop/owo-hardware` (`hardware/`, `firmware/owo-pad/`) | `OwO-Workshop/owo-hardware` (`host/web/`) | `OwO-Workshop/owo-hardware` (`host/helper-macos/`) |
| **Package / Binary** | `@owo-workshop/protocol`, `@owo-workshop/mcp` (`owo-terminal-mcp`) | QMK/Vial `.uf2` firmware | `@owo-workshop/web` (static bundle) | `OwO Helper.app` (`OwOHelper`) |
| **Bundle ID / Signature** | - | USB `VID 0x1209` (`pid.codes` PID) | - | `dev.constdecimalserrno.owo-helper` · HotKey sig `"owo!"` (`0x6F77_6F21`) |
| **Config / Env** | `OWO_SERIAL_PORT`, `OWO_RESPONSE_TIMEOUT_MS` | Onboard EEPROM via Vial WebHID | Browser local state only (zero server) | `~/.config/owo/actions.json` (auto-migrates `~/.config/uwu/`) |
| **Transport** | Native USB CDC-ACM (`VID 0x303A`, Port 2) + `CP2102N` UART0 (`VID 0x10C4`, Port 3) | 5-pin Magnetic Pogo (Port 4) or Rear USB-C (USB HID / Vial WebHID) | WebSerial + Vial WebHID (Chromium) | Carbon `HIToolbox` hotkeys + `owo-mux` `control.sock` / AppleScript |
| **License** | Apache-2.0 (sw/fw) + CERN-OHL-P-2.0 (hw) | Apache-2.0 (core) + CERN-OHL-P-2.0 (hw) + GPLv2 QMK `.uf2` notice | Apache-2.0 (+ OFL-1.1 self-hosted fonts) | Apache-2.0 |

---

## 3. Architecture & Key Components

### Hardware & Host Topology

```text
Host Apple Silicon Mac (USB-C, single power + data cable, <= 1.15 A worst case)
 └─ OwO Terminal S1-Audio V3 (78 x 67 x 50 mm, Single Motherboard 70 x 48 mm)
     └─ Microchip USB2514B-AEZC (4-Port USB 2.0 Hub, CFG_SEL=00, NON_REM=00)
         ├─ Port 1 -> Rear USB-C (GCT USB4105 + TPS2553DBVR + USBLC6-2SC6) -> Wooting UwU / peripheral
         ├─ Port 2 -> ESP32-S3-WROOM-1-N16R8 Native USB (CDC Wire Protocol v1 / WebSerial / JTAG)
         ├─ Port 3 -> Silicon Labs CP2102N-A02-GQFN24R -> UART0 + DTR/RTS Unbrickable Auto-Reset
         └─ Port 4 -> Front 5-Pin Magnetic Pogo (Mill-Max 829-22-005 @ Z=10.17 mm, TPS2553DBVR gated by POGO_DOCK_ID ADC)
                      └─ OwO Pad (78 x 40 x 20 mm, Mill-Max 399-10-105 flat gold targets + Rear USB-C)
                          ├─ RP2040 + GD25Q16ESIGR + TPS2116DRLR power mux + TS3USB221ARSER USB mux
                          ├─ 3x 5-pin Kailh MX hot-swap + Cherry MX2A-G1NA (TTC Silent BW V2 compatible) + XDA PBT
                          └─ 7x dual-side SK6812MINI-E RGB (<= 148.2 mA cap, coplanar Z = 4.5-6.7 mm)
```

### Part 1: OwO Terminal (`S1-Audio V3`)
- **Mechanical & PCBs (`hardware/`, `ADR-0011`, `ADR-0012`):** CNC 6061-T6 matte-black anodized shell (`6x` flank ribs, `35.0°` display ramp, rear hex micro-dot grille), `3.5 mm` C36000 satin-brass weighted skirt with milled `Mill-Max 829` tail-relief and `-X` ESP32-S3 RF relief pockets, `2.2 mm` smoky polycarbonate Diffuser Rim (`Z = 4.5-6.7 mm`), and 4-layer Matte Black LPI + ENIG `2U"` Single Motherboard (`70.0 x 48.0 x 1.6 mm`).
- **Subsystems (`firmware/components/{owo_core,owo_drivers}`, `firmware/main/app_main.c`):**
  - **Display:** `2.41"` `600x450` `RM690B0` QSPI AMOLED (`BOE B024JMV-N50-6DP0` / `AB-J240-A800R`), double-buffered RGB565 in 8 MB Octal PSRAM (`GPIO35-37` strictly `NC`), targeting 60 FPS avatars & Status Cards.
  - **Rear Audio (`V3`):** `MAX98357AETE+T` (`6 dB`, `1.61 W` `0%` clip) behind a 3rd `TPS2553DBVR` soft-start switch (keeping upstream unswitched VBUS `<= 9.1 uF` USB-compliant) driving factory-sealed `Same Sky CES-693118-34L200` (`F0 = 300 Hz`) with a mandatory firmware `300 Hz` 2nd-order Butterworth HPF.
  - **Ambient RGB:** `6x SK6812MINI-E` via `SN74LV1T34DBVR` level shifter driven by ESP32-S3 RMT with a hard software current cap (`<= 150-200 mA`, default `180 mA`).
  - **Wire Protocol v1 (`docs/PROTOCOL.md`, `host/protocol/`):** Canonical COBS framing (`0x00` delimiter, `4096` B max raw frame), `CRC-16/CCITT-FALSE` (`0x1021`, init `0xFFFF`), 4 frame types (`COMMAND`, `BINARY_PIXEL`, `RESPONSE`, `EVENT`), 14 permanent error codes, supporting `hello`, `device.info`, `avatar.set`, `anim.play`, `foley.play`, `card.show`/`card.clear`, `frame.push`, `rgb.set`, `asset.*`, `config.*`, `telemetry.state` (`20-30 Hz` subscribed only), and `system.factory_wipe`.
- **Mini MCP Server (`host/mcp/`):** TypeScript strict stdio MCP server exposing 6 locked v1 tools (`set_avatar_state`, `play_foley`, `set_ambient_rgb`, `show_status_card`, `clear_card`, `get_terminal_status`) for any MCP client (Claude Code, Antigravity, Codex, OpenCode, Cursor, Goose, Zed). Stays alive when hardware is unplugged and returns structured `DEVICE_NOT_CONNECTED` JSON.

### Part 2: OwO Pad
- **Dual-Mode Hardware (`ADR-0011`, `ADR-0012`):** Co-leveled PCB (`Z = 7.30-8.90 mm`) matching Terminal's Z-datum so `Mill-Max 399-10-105-10-008000` flat gold targets mate directly at `Z_pogo = 10.17 mm` with zero riser PCBs. Captive blind `Ø8x3 mm` N52 magnets + bolted `1018` steel keeper (`~1.39 kgf` net retention, zero pull-out). `TI TPS2116DRLR` (USB-C priority, true reverse-current blocking) + `TI TS3USB221ARSER` arbitrate docked vs detached USB-C safely.
- **Locked Conflict-Free 4-Layer "Talk / Hop / Confirm" Keymap (`firmware/owo-pad/`, `TERM-04`):**
  - **Layer 0 (`LAYER_BASE`):** Left = `KC_RCTL` *(unwrapped zero-lag Talk modifier)* · Middle = `LT(LAYER_MACROS, KC_F13)` *(Tap = Hop)* · Right = `LT(LAYER_RGB, KC_ENT)` *(Tap = Confirm)*.
  - **Layer 1 (`LAYER_MACROS`, Hold Middle):** Left = `KC_F16` (Macro 1) · Right = `KC_F17` (Macro 2).
  - **Layer 2 (`LAYER_RGB`, Hold Right):** Left = `KC_F18` (Macro 3) · Middle = `LT(LAYER_UTILITY, RGB_MOD)`.
  - **Layer 3 (`LAYER_UTILITY`, Hold Right -> Hold Middle):** Left = `QK_BOOT` · Right = `EE_CLR`.

### Part 3: OwO Studio
- **Static SPA (`host/web/src/`):** Built with Vite + TypeScript strict mode (`serial-adapter.ts`, `terminal-controller.ts`, `pad-controller.ts`, `flasher.ts`, `digital-twin.ts`, `amoled-canvas.ts`, `foley-audio-preview.ts`, `twin-state.ts`).
- **3D Digital Twin:** Real-time 60 FPS Three.js scene driven by the actual COBS+CRC16 Wire Protocol v1 codec (`VirtualOwoTerminal` in offline mode, live WebSerial/WebHID + `telemetry.state` when plugged in), showing live AMOLED canvas texture, coplanar glowing Diffuser Rim, Foley acoustic ripples, physical keycap `3.6 mm` travel, and magnetic dock/undock animation.
- **Self-Hosted Fonts:** Bundles subsetted OFL-1.1 `Space Grotesk` + `JetBrains Mono` `.woff2` files (`< 30 kB` budget) with license notices and zero Google Fonts / CDN calls.

### Part 4: OwO Helper
- **Pure Functional Core + Thin AppKit Shell (`host/helper-macos/`):**
  - `core.swift`: Pure, side-effect-free `decide(_ key: Key, _ world: World) -> Effect` covering `Hop` (OwO Mux first, then iTerm2/Ghostty cycle) and `Macro 1-3` (`type`, `run`, `script`), fully unit-tested by `tests.swift` without spawning windows or sockets.
  - `main.swift`, `menubar.swift`, `setup.swift`, `icon.swift`: Zero external dependencies (AppKit, `Carbon.HIToolbox`, `SMAppService` login item), `18x18` pt monochrome template menu-bar `OwO` icon, procedural squircle `.icns`, guided Setup wizard supporting **OwO Pad (3-key)**, **Wooting UwU (6-key)**, and **Custom Keypad** profiles, plus configurable hotkey overrides.

---

## 4. Apple Silicon Host vs MCU Firmware Performance Design

This repository spans two explicit execution domains locked in [`CHARTER.md`](../CHARTER.md) §2:

### Apple Silicon Host (`aarch64-apple-darwin`)
- **OwO Helper (`host/helper-macos/`):** Compiled strictly for `arm64-apple-macos` with `-O -whole-module-optimization`. Uses kernel event-driven Carbon hotkeys (`RegisterEventHotKey`) with zero background polling loops (`0%` idle CPU, zero idle wakeups). Bounds `owo-mux` socket probing to `<= 500 ms` so Hop never stalls keyboard focus.
- **OwO Terminal MCP (`@owo-workshop/mcp`):** Event-driven Node.js (`>= 22.12.0`) stdio transport with lazy serial port discovery (`VID 0x303A` filter) and bounded `1500 ms` command timeouts.
- **OwO Studio (`host/web/`):** Runs at 60 FPS on Apple Silicon Metal-backed WebGL (Three.js) with zero server round-trips; `telemetry.state` streams at `20-30 Hz` only while a configurator tab is subscribed (`0` overhead when disconnected).

### Desk Hardware MCUs (`ESP32-S3` & `RP2040`)
- **OwO Terminal (`ESP32-S3-WROOM-1-N16R8`):** Non-blocking DMA everywhere - QSPI DMA for `600x450` RGB565 double-buffered AMOLED refresh (60 FPS), I2S DMA with real-time `300 Hz` biquad HPF for zero-underrun Foley playback, and hardware RMT peripheral for deterministic `SK6812MINI-E` timing. Host unit test suite builds and runs under ASan + UBSan (`make -C firmware test`) for both `terminal_v3` and `waveshare_241` targets.
- **OwO Pad (`RP2040`):** Deterministic QMK 1000 Hz USB HID key scan with zero-wrapper `KC_RCTL` on Key 0 for instant push-to-talk latency, plus `VialRGB` capped at brightness `<= 85` (`<= 148.2 mA`).

---

## 5. Security-to-a-Fault Threat Model & Invariants

Per [`policies/security.md`](../policies/security.md):

| Surface | Threat | Enforced Invariant |
|---|---|---|
| **5-Pin Magnetic Pogo Dock (`ADR-0012`)** | Exposed live 5V pins shorting on paperclips, keys, or metallic bezels | Terminal Port 4 `TPS2553DBVR` has a `10 kΩ` hardware pull-down (`0.00 V` during boot/reset). Firmware energizes 5V **only** when debounced median-of-3 `POGO_DOCK_ID_ADC` sits cleanly inside `1.35-1.95 V` (undocked `> 2.8 V` -> OFF; dead short `< 0.5 V` -> REJECTED). |
| **USB Wire Protocol v1 & Firmware** | Malformed serial bytes crashing MCU, accidental flash wipe, or stray reset on connect | Canonical COBS + `CRC-16/CCITT-FALSE` + strict `4096` B frame cap; malformed frames return structured NACK and resync cleanly. `system.factory_wipe` requires exact `"confirm":"FACTORY_WIPE"` (`ERR_CONFIRMATION_REQUIRED`). Host auto-discovery strictly targets `VID 0x303A` (Port 2) and skips `CP2102N` `VID 0x10C4` (Port 3) so DTR/RTS auto-reset never fires during normal use. |
| **OwO Studio Web Surface** | XSS, CDN supply-chain compromise, drive-by serial/HID access | Strict CSP (`default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'none'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'`). Zero third-party runtime fetches. WebSerial/WebHID permissions requested only on explicit click. |
| **OwO Helper (`host/helper-macos/`)** | Force-unwrap crashes, untrusted `actions.json` ambiguity, dual-instance key fights, TCC abuse | Zero force unwraps on untrusted JSON/IPC. Each `actions.json` entry must hold **exactly one** key (`type`, `run`, or `script`). Refuses to register login item from `/Volumes/` or `/AppTranslocation/`. Single-instance guard terminates legacy `dev.constdecimalserrno.uwu` cleanly. Fails closed with an explicit Accessibility status prompt when permission is missing. |
| **TypeScript & Supply Chain** | Unvalidated MCP/WebSerial payloads, vulnerable packages | `"strict": true` + `"noUncheckedIndexedAccess": true`, runtime schema validation on all MCP/serial inputs, committed `package-lock.json`, `npm ci`, `npm audit --omit=dev`, and GitHub Pages deploys strictly via SHA-pinned manual `workflow_dispatch`. |

---

## 6. Interfaces & Integration Points

- **With OwO Spec:** Syncs `.owo-spec/` via `scripts/sync-spec.sh`; harmonizes `host/protocol/src/constants.ts`, firmware avatar accents, and `OwO Studio` CSS custom properties with `tokens/tokens.json` & `tokens/tokens.css`.
- **With OwO Mux:**
  - **OwO Helper -> OwO Mux:** On `F13` Hop, probes `~/Library/Application Support/owo-mux/control.sock` (`<= 500 ms`) and calls `owo-mux ctl sessions next-attention` / `sessions cycle next` first, falling back to iTerm2/Ghostty AppleScript if Mux is absent. Example `new-agent-session.sh` uses `owo-mux ctl sessions create` when Mux is live.
  - **OwO Mux -> OwO Terminal (`MUX-06`):** Optional opt-in bridge sends aggregate session state to OwO Terminal over USB CDC Wire Protocol v1 (`avatar.set`, `foley.play`, `rgb.set`).
- **With OwO Speak:** OwO Pad's Key 0 (`KC_RCTL`, unwrapped zero-lag Talk modifier) pairs directly with **OwO Speak** (and system dictation) for push-to-talk / hands-free local voice prompting with zero dependency on OwO Helper.
- **With OwO Harness:** OwO Helper's `~/.config/owo/actions.json` can bind any OwO Harness macro (`new-ticket.sh`, `new-chat.sh`) directly to OwO Pad `F16`-`F18` macro keys.
- **With Any External Agent:** `@owo-workshop/mcp` (`owo-terminal-mcp`) gives Claude Code, Antigravity, Codex, OpenCode, Cursor, Windsurf, Zed, or Goose direct control over OwO Terminal with zero dependency on OwO Mux or OwO Harness.

---

## 7. Non-Goals & Open Architecture Decisions

### Non-Goals
- Hosting an on-device HTTP server or captive Wi-Fi portal on `ESP32-S3` or `RP2040` (`ADR-0004`).
- Adding physical buttons, rotary encoders, touchscreens, tally LEDs, or wall power bricks to OwO Terminal (`ADR-0002`, `ADR-0011`).
- Turning OwO Helper into a hardware configurator (hardware configuration belongs exclusively in OwO Studio per `ADR-0013`).
- Shipping Intel `x86_64` or Windows/Linux native builds of OwO Helper (`CHARTER.md` Pillar 3).

### Open Architecture Decisions
1. **Official `pid.codes` USB PID Registration (`TERM-05`):** Replace temporary OwO Pad PID `0x0002` under `VID 0x1209` with a permanently assigned `pid.codes` PID atomically across `keyboard.json`, `vial.json`, `host/protocol`, `OwO Studio` WebHID filters, and docs.
2. **Developer ID Notarization for `OwOHelper.dmg`:** Align `OwO Helper.app` release packaging with `owo-mux` `ADR-0005` (Developer ID signing + Apple notarization on `macos-15` CI) so macOS Accessibility permissions survive upgrades cleanly instead of resetting on ad-hoc CDHash changes.
3. **Future `v2` Articulated `OwO Arm` Extensibility:** Keep `telemetry.state` JSON fields extensible for future articulated hardware bodies without breaking `v1` `S1-Audio V3` Wire Protocol framing or `OwO Studio`'s 3D Digital Twin contract.
