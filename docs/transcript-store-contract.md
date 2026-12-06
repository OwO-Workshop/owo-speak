# OwO Speak Transcript Store & Passive OwO Mux Control Contract

This document specifies the encrypted-at-rest local Transcript Store (`crates/owo-store`),
validated personal dictionary/snippets loaders, explicit manual Markdown export, and the
opt-in read-only `control.sock` IPC protocol exposed for passive `OwO Mux` integration.

---

## 1. Zero-Plaintext On-Disk Guarantee

- **No plaintext transcripts or index metadata are ever written to disk automatically.**
  Saving, updating, listing, or deleting transcripts never creates `.md` or `index.json` files.
- Plaintext Markdown is produced **only** when the user explicitly invokes
  `TranscriptStore::export_markdown(id, dest_dir, filename)`.
- Because transcripts remain encrypted at rest, `OwO Mux` (and any other local tool) **never**
  reads plaintext transcript files from disk. Cross-product access flows exclusively through the
  opt-in, `getpeereid()`-authenticated `control.sock` described in Section 5.
- All decrypted payloads, serialization buffers, and IPC frames use zeroizing containers
  (`SensitiveBytes`, `Zeroizing<Vec<u8>>`, `Zeroizing<String>`, `ZeroizeOnDrop`) and redacted
  `Debug` formatting (`[REDACTED]`).

---

## 2. Encrypted On-Disk Layout & Permissions

All private paths are created and verified via `owo_core::fs`:

| Path | Mode | Contents |
|---|---|---|
| `~/Library/Application Support/owo-speak/` | `0700` | Application support root |
| `~/Library/Application Support/owo-speak/transcripts/` | `0700` | Encrypted Transcript Store root |
| `~/Library/Application Support/owo-speak/transcripts/<id>.owot` | `0600` | AEAD-encrypted `StoredTranscript` JSON payload |
| `~/Library/Application Support/owo-speak/transcripts/index.enc` | `0600` | AEAD-encrypted `StoreIndex` metadata JSON payload |
| `~/Library/Application Support/owo-speak/control.sock` | `0600` | Opt-in read-only Unix domain socket (absent by default) |
| `~/.config/owo/speak/` | `0700` | Personal dictionary & snippets config directory |
| `~/.config/owo/speak/dictionary.toml` | `0600` | Optional plaintext TOML personal dictionary (`[[entries]]`) |
| `~/.config/owo/speak/snippets.toml` | `0600` | Optional plaintext TOML Sentinel Snippets (`[[snippets]]`) |
| `~/.config/owo/speak/dictionary.owoc` | `0600` | Optional AEAD-encrypted personal dictionary |
| `~/.config/owo/speak/snippets.owoc` | `0600` | Optional AEAD-encrypted Sentinel Snippets |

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

Every `.owot`, `index.enc`, and `.owoc` file uses `owo_core::crypto`'s binary AEAD envelope:

```text
+------------------+------------------------+-------------------+---------------------------+
| Magic (4 bytes)  | Format Version (2 B)   | Nonce (12 bytes)  | Ciphertext + Tag (16 B+)  |
| "OWOT"           | Big-endian u16 (= 1)   | OS CSPRNG 96-bit  | ChaCha20-Poly1305         |
+------------------+------------------------+-------------------+---------------------------+
```

- **Key management:** 256-bit symmetric master key supplied via `owo_core::KeyProvider`
  (production: macOS Data Protection Keychain `WhenUnlockedThisDeviceOnly`,
  `kSecAttrSynchronizable = false`; headless CI: `InMemoryKeyProvider`).
- **Domain-separated AAD:**
  `b"OWOT-AAD" || format_version_be16 || record_id_len_be32 || record_id_utf8`
  - Transcript record `<id>.owot`: `record_id = <id>` (also cross-checked against the decrypted
    `record.record_id` after decryption).
  - Store index `index.enc`: `record_id = "index"`.
  - Encrypted dictionary `dictionary.owoc`: `record_id = "config:dictionary"`.
  - Encrypted snippets `snippets.owoc`: `record_id = "config:snippets"`.
- **Tamper / swap guarantee:** Flipping any header, ciphertext, or Poly1305 tag byte, truncating
  a file, using the wrong key, or renaming `<id-a>.owot` to `<id-b>.owot` (or swapping
  `dictionary.owoc` with `snippets.owoc`) fails closed with a typed crypto error.

### Decrypted JSON Payloads & Bounds

- **`StoredTranscript` (`<id>.owot`, max `16 MiB` encrypted file):**
  `payload_version = 1`, `record` (`TranscriptRecord` with monotonic `start_ms` and
  `host_time_ns`, max `50,000` segments), `updated_at_unix_ms`, optional `title` (`<= 256` chars),
  optional `app_context` (`bundle_id`, `app_name`, `tone`), and `clean_text` (`<= 8 MiB`).
- **`StoreIndex` (`index.enc`, max `4 MiB` encrypted file):**
  `schema_version = 1`, `entries: Vec<TranscriptSummary>` (max `50,000` entries, sorted newest
  `updated_at_unix_ms` descending, tie-broken by `id` ascending).
- **Vocabulary (`dictionary.toml`/`dictionary.owoc`, `snippets.toml`/`snippets.owoc`, max `512 KiB`):**
  - `dictionary.toml`: `[[entries]]` (`canonical`, `phonetic_aliases`, `case_sensitive`), max `2,000` entries.
  - `snippets.toml`: `[[snippets]]` (`trigger`, `payload`), max `1,000` entries.
  - `VocabLoadMode`: `EncryptedPreferred` (default; fails closed with `MissingMasterKey` if
    `*.owoc` exists and no key provider is available, never silently downgrading),
    `PlaintextOnly`, or `EncryptedOnly`.

---

## 4. Explicit Manual Markdown Export

`TranscriptStore::export_markdown(id, dest_dir, filename)`:

1. Validates `id` and rejects `/tmp` or `/private/tmp` destinations.
2. Loads and authenticates `<id>.owot` (fails with `StoreError::TranscriptNotFound` without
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

- **Default-ON for headless Speak (ADR-0003):** `SpeakConfig.mux_control_socket_enabled` defaults to
  `true` so `owo ui speak` (via `owo-control`'s `/api/svc/speak/<tool>` proxy) can control
  dictation/meetings, copy/flag transcripts, and query/request macOS TCC permissions out of the
  box. Users can still opt out by setting `mux_control_socket_enabled = false` in `speak.toml`, in
  which case `ControlSocketServer::bind_if_enabled` returns `Ok(None)` without creating directories
  or binding any socket.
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
  `meeting.stop`, `transcript.copy_last`, `transcript.flag_last`, `permissions.status`,
  `permissions.request`, `permissions.open_settings`) bridge to the live `owo-ui` process over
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
    "version": "0.1.0",
    "protocol_version": 1,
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
| `invalid_request` | Empty frame, malformed JSON, unknown verb, mutation verb, or extra fields |
| `invalid_transcript_id` | Transcript ID failed strict slug validation (`..`, `/`, control chars, reserved `index`) |
| `invalid_pagination` | `limit == 0` or `limit > 100` |
| `not_found` | Requested transcript ID does not exist |
| `missing_master_key` | Encrypted data exists on disk, but `KeyProvider` returned no key |
| `record_id_mismatch` | Decrypted `record.record_id` disagreed with requested ID/AAD |
| `crypto_error` | AEAD decryption, Poly1305 tag, envelope header, or version check failed |
| `security_error` | Symlink, insecure permissions, `/tmp`, or path-escape violation |
| `limit_exceeded` | Payload or collection size exceeded enforced security cap |
| `lock_poisoned` | An internal lock was poisoned by a panicked thread; a poisoned live state clears on the next full state update |
| `store_error` | Other typed storage or I/O failure |
