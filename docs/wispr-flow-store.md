# Wispr Flow local store

What `scripts/compare-wispr/wispr.py` reads, found on Wispr Flow 1.6.1834 (Electron 43, macOS). Wispr has no API; this is the only source of its raw output. Never write to these files.

## Paths

All under `~/Library/Application Support/Wispr Flow/`:

| Path | What it is |
|------|------------|
| `flow.sqlite` (+ `-wal`, `-shm`) | Main SQLite store, WAL mode, written by Sequelize. Recent rows can sit only in `-wal`. |
| `config.json` | App settings, including shortcuts. |
| `meetings/<uuid>/refined.ndjson` | Meeting transcripts (not used by the adapter). |

The adapter copies `flow.sqlite` and `flow.sqlite-wal` to a temp dir and opens the copy, so it never touches Wispr's files, `-shm` included.

## Dictation history: table `History`

One row per dictation. The full DDL is in `scripts/compare-wispr/fixtures/history-schema-1.6.1834.sql`. Fields that matter for comparison:

| Column | Type | Meaning |
|--------|------|---------|
| `transcriptEntityId` | VARCHAR(36), PK | Row id (UUID) |
| `asrText` | TEXT | Raw speech recognition output |
| `formattedText` | TEXT | After Wispr's AI formatting |
| `editedText`, `pastedText`, `toneMatchedText` | TEXT | Later variants |
| `timestamp` | DATETIME | Text `YYYY-MM-DD HH:MM:SS.SSS +00:00` (Sequelize's format) |
| `audio`, `builtInAudio` | BLOB | Recorded audio, if kept |
| `screenshot` | BLOB | Screen context, if kept |
| `app`, `url` | VARCHAR | Where the text went |
| `duration`, `speechDuration`, `numWords`, `e2eLatency` | numbers | Stats |
| `micDevice`, `language`, `detectedLanguage`, `status`, `appVersion` | TEXT | Context |

The adapter returns every column. BLOBs come back as `{"bytes", "sha256"}`. The adapter treats the store as changed (`store_format_changed`) when `History` is gone, any of `transcriptEntityId`, `asrText`, `formattedText`, `timestamp`, `app` is missing, or a `timestamp` doesn't parse.

Not yet checked against a real row (History was empty when this was written): the timestamp format, taken from `Meetings.createdAt` in the same store, and whether `timestamp` marks the start or end of a dictation. `read` waits `--wait-seconds` (default 20) past the stop time to cover either.

## Shortcuts: `config.json`

`prefs.user.shortcuts` maps macOS key codes joined by `+` (sorted) to an action. One action can have several bindings, e.g.:

```json
{"53": "dismiss", "47+55": "ptt", "49+63": "popo", "49+55+58+59": "popo", "46+58": "open_meeting_recorder"}
```

`popo` is the hands-free toggle. One keypress starts and the next stops, so `start` while Wispr is already listening turns it off. Its default binding, `49+63`, is Space+Fn. Fn (63) can't be posted as a synthetic key event, so the adapter reads Wispr's one `popo` binding without Fn and posts that, e.g. Control+Option+Command+Space (`49+55+58+59`). If Wispr has none, or more than one, the adapter refuses and says how to fix it. To choose one yourself, name it in `~/.owo/products/speak/compare/wispr.json`:

```json
{"hands_free_shortcut": "2+55+58+59"}
```

The adapter refuses to post a shortcut that Wispr doesn't bind to `popo`. It never uses `ptt` (push-to-talk), because holding a synthetic key down for a whole run breaks easily. It posts keyboard CGEvents (modifiers down, key down and up, modifiers up) to the HID event tap. The app that runs it, a terminal or owod, needs Accessibility access. Without it, `start` fails before posting anything.

Common key codes: 55/54 Command, 56/60 Shift, 58/61 Option, 59/62 Control, 63 Fn, 49 Space, 2 D.
