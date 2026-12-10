# ADR-0003: Control Socket Default-ON for Headless OwO Speak

- **Status:** Accepted
- **Date:** 2026-12-06
- **Issue:** `OwO-Workshop/owo-speak#97`
- **Spec Reference:** `OwO-Workshop/owo-spec#12` (`products/owo-control.md` §3a, `products/owo-speak.md`)

## Context

The OwO Line moved to a headless architecture: no product ships a native settings window or a menu-bar status item, and all settings/controls open through `owo ui <surface>` backed by `owo-control`'s `/api/svc/<service>/<tool>` product RPC proxy.

Previously, `SpeakConfig.mux_control_socket_enabled` defaulted to `false` because `control.sock` only served optional read-only transcript queries for `OwO Mux` and users could manage dictation, meetings, transcripts, and TCC permissions from the native menu bar.

With the menu bar removed (`#98`), `control.sock` becomes the sole headless control plane for `owo ui speak` (`dictation.start|stop`, `meeting.start|stop`, `transcript.copy_last`, `transcript.flag_last`, `permissions.status`, `permissions.request`, `permissions.open_settings`). If `control.sock` defaulted to `false`, a fresh headless install could not use `owo ui speak` to request Microphone/Accessibility permissions or trigger dictation/meetings.

## Decision

1. **`SpeakConfig.meetings.control_socket_enabled` defaults to `true`** (both in `SpeakConfig::default()` and when omitted in `~/.config/owo/speak.toml`; legacy `mux_control_socket_enabled` is migrated in-memory).
2. **Explicit opt-out remains supported:** setting `[meetings] control_socket_enabled = false` in `speak.toml` disables binding completely (`ControlSocketServer::bind_if_enabled` returns `Ok(None)` without creating directories or binding a socket).
3. **Security boundaries remain strict and fail-closed:**
   - `0600` Unix domain socket inside a verified `0700` user-owned directory (no TCP listeners, zero network symbols in `owo-ui`).
   - Mandatory `getpeereid(2)` same-UID peer authentication before reading any request byte.
   - Bounded `16 KiB` request frames, `2 s` socket I/O timeouts, `deny_unknown_fields` on every request schema, and zero shell/arbitrary command verbs.
   - `permissions.request` executes in-process inside `OwO Speak.app` (bridged over stdin/stdout pipes from the sibling `owo-speak control-socket serve` helper) so macOS TCC prompts are always raised by Speak itself, never by a web page.
   - External MCP agent access (`owo_speak_*`) remains independently gated by `~/.config/owo/mcp-policy.toml` (default `allow`; opt-in `prompt-user`/`read-only`/`deny`).

## Consequences

- Fresh headless `OwO Speak` installs work out of the box with `owo ui speak` and `owo-control`'s product RPC proxy.
- Security-sensitive users who want zero local IPC can still set `[meetings] control_socket_enabled = false` in `speak.toml`.
- Follow-up: propagate this default-ON note to `OwO-Workshop/owo-spec` (`products/owo-speak.md` and `schemas/v1/speak.schema.json`) without hand-editing `.owo-spec/` in this repo.
