# ADR-0004: Native-First Vetting Gate & Structural Ratchet

- **Status:** Accepted
- **Date:** 2026-12-10
- **Issue:** `OwO-Workshop/owo-speak#288`
- **Tracker:** `OwO-Workshop/owo-speak#293`

## Context

An audit of `OwO-Workshop/owo-speak` identified four structural regressions that accumulate maintenance cost and risk:

1. **Monolithic god-files:** `crates/owo-app/src/live_app.rs` (8,664 LOC), `crates/owo-app/src/abilities.rs` (4,540 LOC), `crates/owo-app/src/commands.rs` (3,416 LOC), and `crates/owo-store/src/control_socket.rs` (3,046 LOC) concentrate unrelated responsibilities into single files.
2. **Duplicate UI renderer:** `crates/owo-app/src/ui_webview.rs` (1,239 LOC of inline HTML/CSS/JS string building) duplicates the canonical `bundle/ui/` assets (`index.html`, `styles.css`, `app.js`).
3. **Hand-rolled FFI `unsafe` shims:** `crates/owo-macos/src/macos_sys.rs` hand-rolls `extern "C"` CoreFoundation/AVFoundation shims despite typed `objc2-*` crates already present in `Cargo.toml`.
4. **Silent error drops:** IPC and audio send paths discard `Result` errors instead of logging or propagating them (`RULE-025`).

Without an automated CI gate, structural debt creeps back after cleanup waves.

## Decision

1. **Native-first FFI vetting:** Prefer typed `objc2-*` / workspace crates already in `Cargo.toml` over hand-rolled `extern "C"` or `objc_msgSend` shims. Any new `unsafe` block must stay within the pinned ceiling or replace a larger unsafe surface.
2. **Single-source UI:** `bundle/ui/` is the sole UI asset source. Inline HTML/CSS/JS string-builder renderers in Rust are prohibited once `ui_webview.rs` is retired (`max_duplicate_ui_loc = 0`).
3. **Machine-enforced ratchet (`scripts/check-override-ratchet.py` + `scripts/override-ceiling.json`):**
   - Runs on every CI pass via `scripts/ci.sh` (including `--self-test`).
   - Strips Rust comments, string literals, and char literals before scanning so docstrings and error messages never false-positive.
   - Enforces upper bounds on:
     - `max_duplicate_ui_loc`
     - `max_live_app_file_loc`, `max_abilities_file_loc`, `max_commands_file_loc`, `max_control_socket_file_loc`
     - `max_workspace_unsafe`, `max_workspace_unsafe_files`, `max_macos_sys_unsafe`
   - Prints `ratchet-down hint:` lines whenever actual counts fall below the pinned ceilings so follow-up waves tighten `scripts/override-ceiling.json` monotonically.

## Consequences

- CI blocks any PR that reintroduces duplicate UI code, grows god-files past their pinned ceiling, or adds unbudgeted `unsafe` tokens.
- Waves 1–4 monotonically ratchet `scripts/override-ceiling.json` downward in the same PRs that remove debt.
