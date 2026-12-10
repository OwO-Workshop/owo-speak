# OwO Speak Transcript Store & Local Control Socket Contract

This document specifies the encrypted-at-rest local Transcript Store (`crates/owo-store`),
validated personal dictionary/snippets loaders, explicit manual Markdown export, and the
default-ON `control.sock` local query and Service RPC IPC protocol (opt-out via
`[meetings] control_socket_enabled = false`) exposed for `owo ui speak` and optional `OwO Mux`
integration.

---

## 1. Zero-Plaintext On-Disk Guarantee

- **No plaintext transcripts or index metadata are ever written to disk automatically.**
  Saving, updating, listing, or deleting transcripts never creates `.md` or `index.json` files.
- Plaintext Markdown is produced **only** when the user explicitly invokes
  `TranscriptStore::export_markdown(id, dest_dir, filename)`.
- Because transcripts remain encrypted at rest, `OwO Mux` (and any other local tool) **never**
  reads plaintext transcript files from disk. Cross-product access flows exclusively through the
  default-ON (opt-out), `getpeereid()`-authenticated `control.sock` described in Section 5.
- All decrypted payloads, serialization buffers, and IPC frames use zeroizing containers
  (`SensitiveBytes`, `Zeroizing<Vec<u8>>`, `Zeroizing<String>`, `ZeroizeOnDrop`) and redacted
  `Debug` formatting (`[REDACTED]`).

---

## 2. Encrypted On-Disk Layout & Permissions

All private paths are created and verified via `owo_core::fs`:

| Path | Mode | Contents |
|---|---|---|
| `~/Library/Application Support/owo/speak/` | `0700` | Application support root |
| `~/Library/Application Support/owo/speak/vault/` | `0700` | Encrypted `.owoe` vault root |
| `~/Library/Application Support/owo/speak/vault/transcripts/` | `0700` | Encrypted Transcript Store root |
| `~/Library/Application Support/owo/speak/vault/transcripts/<id>.owoe` | `0600` | `owoe-v1` AEAD-encrypted `StoredTranscript` JSON payload |
| `~/Library/Application Support/owo/speak/vault/transcripts/index.enc` | `0600` | `owoe-v1` AEAD-encrypted `StoreIndex` metadata JSON payload |
| `~/Library/Application Support/owo/speak/vault/dictionary.owoe` | `0600` | `owoe-v1` AEAD-encrypted personal dictionary |
| `~/Library/Application Support/owo/speak/vault/snippets.owoe` | `0600` | `owoe-v1` AEAD-encrypted Sentinel Snippets |
| `~/Library/Application Support/owo/speak/control.sock` | `0600` | `getpeereid()`-authenticated Unix domain socket |
| `~/.config/owo/speak.toml` | `0600` | Non-secret declarative configuration (never personal dictionary or snippets) |

### Filesystem Fail-Closed Invariants

- **Atomic writes:** Every encrypted write uses a CSPRNG-named `0600` staging file created with
  `O_CREAT | O_EXCL | O_NOFOLLOW` inside the owned `0700` target directory (never `/tmp` or
  `/private/tmp`), flushed via `sync_all()`, atomically swapped via `rename(2)`, followed by a
  parent directory `sync_all()`.
- **Permission gates:** Existing directories with `mode & 0o022 != 0` or foreign UID ownership
  fail closed (`OwoError::InsecurePermissions`). Private files with any group, world, or special
  mode bits (`mode & 0o7077 != 0`) or foreign UID ownership fail closed.
- **Symlink & traversal refusal:** Symlinks at directory, transcript, index, vocab, or socket
  paths fail closed (`OwoError::SymlinkRejected`). Transcript IDs must be ASCII slugs matching
  `[A-Za-z0-9._-]` (`1..=128` bytes), with no leading `.`, no `..`, no path separators, no control
  characters, and no reserved index names (`index`, `index.enc`, case-insensitive).

---

## 3. AEAD Envelope & AAD Binding Rules

Every `.owoe` and `index.enc` file uses `owo_core::crypto`'s canonical `owoe-v1` binary AEAD envelope:

```text
+------------------+------------------------+-------------+-------------+-------------------+---------------------------+
| Magic (4 bytes)  | Format Version (2 B)   | Alg ID (1B) | Key ID (1B) | Nonce (12 bytes)  | Ciphertext + Tag (16 B+)  |
| "OWOE"           | Big-endian u16 (= 1)   | u8 (= 1)    | u8 (= 1)    | OS CSPRNG 96-bit  | AES-256-GCM               |
+------------------+------------------------+-------------+-------------+-------------------+---------------------------+
```

- **Key management:** 256-bit symmetric master key supplied via `owo_core::KeyProvider`
  (production: macOS Data Protection Keychain `WhenUnlockedThisDeviceOnly`,
  `kSecAttrSynchronizable = false`; headless CI: `InMemoryKeyProvider`).
- **Domain-separated AAD:**
  `b"OWOE-AAD" || format_version_be16 || alg_id || key_id || record_id_len_be32 || record_id_utf8`
  - Transcript record `<id>.owoe`: `record_id = <id>` (also cross-checked against the decrypted
    `record.record_id` after decryption).
  - Store index `index.enc`: `record_id = "index"`.
  - Encrypted dictionary `dictionary.owoe`: `record_id = "vault:dictionary"`.
  - Encrypted snippets `snippets.owoe`: `record_id = "vault:snippets"`.
- **Tamper / swap / legacy guarantee:** Flipping any header, ciphertext, or GCM tag byte, truncating
  a file, using the wrong key, renaming `<id-a>.owoe` to `<id-b>.owoe`, swapping
  `dictionary.owoe` with `snippets.owoe`, or encountering legacy `OWOT`/`.owot`/`.owoc` files fails
  closed with a typed crypto error.

### Decrypted JSON Payloads & Bounds

- **`StoredTranscript` (`<id>.owoe`, max `16 MiB` encrypted file):**
  `payload_version = 1`, `record` (`TranscriptRecord` with monotonic `start_ms` and
  `host_time_ns`, max `50,000` segments), `updated_at_unix_ms`, optional `title` (`<= 256` chars),
  optional `app_context` (`bundle_id`, `app_name`, `tone`), and `clean_text` (`<= 8 MiB`).
- **`StoreIndex` (`index.enc`, max `4 MiB` encrypted file):**
  `schema_version = 1`, `entries: Vec<TranscriptSummary>` (max `50,000` entries, sorted newest
  `updated_at_unix_ms` descending, tie-broken by `id` ascending).
- **Encrypted Vault Vocabulary (`dictionary.owoe`, `snippets.owoe`, max `512 KiB`):**
  - `dictionary.owoe`: `entries` (`canonical`, `phonetic_aliases`, `case_sensitive`), max `2,000` entries.
  - `snippets.owoe`: `snippets` (`trigger`, `payload`), max `1,000` entries.
  - Fails closed with `MissingMasterKey` if `*.owoe` exists and no key is available; plaintext
    `dictionary.toml`/`snippets.toml` storage under `~/.config/owo/speak/` is removed.

---

## 4. Explicit Manual Markdown Export

`TranscriptStore::export_markdown(id, dest_dir, filename)`:

1. Validates `id` and rejects `/tmp` or `/private/tmp` destinations.
2. Loads and authenticates `<id>.owoe` (fails with `StoreError::TranscriptNotFound` without
   creating `dest_dir` if absent).
3. Renders deterministic timestamped Markdown into a `Zeroizing<String>` buffer:
   - `[MM:SS.s] Me: ...`
   - `[MM:SS.s] Others: ...`
   - `[MM:SS.s] Speaker N: ...`
4. Atomically writes the file at mode `0600` inside verified `0700` `dest_dir` with symlink and
   traversal checks.

---

## 5. Local Control Socket (`control.sock`) — Queries & Service RPC

### Lifecycle & Authentication

- **Default-ON for headless Speak (ADR-0003):** `SpeakConfig.meetings.control_socket_enabled`
  defaults to `true` so `owo ui speak` (via `owo-control`'s `/api/svc/speak/<tool>` proxy) can
  control dictation/meetings, copy/flag transcripts, and query/request macOS TCC permissions out of
  the box. Users can still opt out by setting `[meetings] control_socket_enabled = false` in
  `speak.toml` (the legacy top-level key is still migrated in-memory for compatibility), in which
  case `ControlSocketServer::bind_if_enabled` returns `Ok(None)` without creating directories or
  binding any socket.
- **Hardened bind:** When enabled, `control.sock` is bound inside a verified `0700` parent
  directory under a serialized `umask(0o077)` guard, set and verified to exact mode `0600` owned
  by `geteuid()`. Existing symlinks or non-socket files at the socket path fail closed.
- **Mandatory peer authentication:** On every accepted connection, the server calls macOS
  `getpeereid(2)` **before reading any payload bytes** and immediately drops any connection whose
  peer effective UID does not equal `geteuid()`.

### Framing Limits

- Transport: newline-delimited JSON over `AF_UNIX` `SOCK_STREAM` (one request/response per
  connection, or NDJSON streaming for `watch_events`).
- Max request frame: `16 KiB` (`16,384` bytes). Oversized frames return `request_too_large`
  without unbounded allocation.
- Read/write socket timeout: `2 seconds`.
- Strict allowlist: zero shell execution or arbitrary file verbs (`deny_unknown_fields` on every
  request schema). Service RPC verbs (`dictation.start`, `dictation.stop`, `meeting.start`,
  `meeting.stop`, `meeting.dismiss_prompt`, `transcript.copy_last`, `transcript.flag_last`,
  `permissions.status`, `permissions.request`, `permissions.open_settings`) bridge to the live
  `owo-ui` process over
  bounded stdin/stdout JSONL pipes so `owo-ui` keeps zero network/socket symbols and raises macOS
  TCC prompts in-process.

### Request & Response Schemas

Every response uses the envelope:
- Success: `{"ok":true,"data":<payload>}\n`
- Failure: `{"ok":false,"error":{"code":"<stable_code>","message":"<diagnostic>"}}\n`

#### 1. `status`

Request:
```json
{"op":"status"}
```
Response:
```json
{
  "ok": true,
  "data": {
    "version": "0.3.2",
    "protocol_version": 2,
    "protocol_semver": "2.0.0",
    "standalone": true,
    "transcript_count": 12,
    "encrypted": true
  }
}
```

#### 2. `list_transcripts`

Request (`offset` defaults to `0`; `limit` defaults to `50`, valid range `1..=100`):
```json
{"op":"list_transcripts","offset":0,"limit":25}
```
Response:
```json
{
  "ok": true,
  "data": {
    "total": 12,
    "offset": 0,
    "limit": 25,
    "transcripts": [
      {
        "id": "meeting-2026-01",
        "mode": "meeting",
        "created_at_unix_ms": 1700000000000,
        "updated_at_unix_ms": 1700000005000,
        "title": "Weekly Sync",
        "app_bundle_id": "us.zoom.xos",
        "app_name": "Zoom",
        "segment_count": 3,
        "duration_ms": 70000
      }
    ]
  }
}
```

#### 3. `get_transcript`

Request:
```json
{"op":"get_transcript","id":"meeting-2026-01"}
```
Response:
```json
{
  "ok": true,
  "data": {
    "record": {
      "record_id": "meeting-2026-01",
      "mode": "meeting",
      "created_at_unix_ms": 1700000000000,
      "host_time_ns": 1000000,
      "segments": [
        {
          "speaker": "me",
          "start_ms": 1200,
          "end_ms": 4500,
          "host_time_ns": 1200000000,
          "text": "Hello team."
        }
      ]
    },
    "updated_at_unix_ms": 1700000005000,
    "title": "Weekly Sync",
    "app_context": {
      "bundle_id": "us.zoom.xos",
      "app_name": "Zoom",
      "tone": "professional"
    },
    "clean_text": "Hello team.",
    "markdown": "# Weekly Sync\n\n- ID: `meeting-2026-01`\n..."
  }
}
```

#### 4. `list_snippets`

Request:
```json
{"op":"list_snippets"}
```
Response:
```json
{
  "ok": true,
  "data": {
    "snippets": [
      {
        "trigger": "standup link",
        "payload": "https://example.invalid/standup"
      }
    ]
  }
}
```

### Error Codes

| `error.code` | Condition |
|---|---|
| `request_too_large` | Request frame exceeds `16 KiB` (`16,384` bytes) |
| `invalid_request` | Empty frame, malformed JSON, unknown verb, or extra fields |
| `invalid_transcript_id` | Transcript ID failed strict slug validation (`..`, `/`, control chars, reserved `index`) |
| `invalid_pagination` | `limit == 0` or `limit > 100` |
| `not_found` | Requested transcript ID does not exist |
| `missing_master_key` | Encrypted data exists on disk, but `KeyProvider` returned no key |
| `record_id_mismatch` | Decrypted `record.record_id` disagreed with requested ID/AAD |
| `crypto_error` | AEAD decryption, AES-256-GCM tag, envelope header, or version check failed |
| `security_error` | Symlink, insecure permissions, `/tmp`, or path-escape violation |
| `limit_exceeded` | Payload or collection size exceeded enforced security cap |
| `lock_poisoned` | An internal lock was poisoned by a panicked thread; a poisoned live state clears on the next full state update |
| `store_error` | Other typed storage or I/O failure |
