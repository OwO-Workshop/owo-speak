# compare-wispr

Records one stretch of speech with OwO Speak and Wispr Flow at the same time, and puts the audio, both raw outputs and a side-by-side `index.md` in one folder.

## Run it

```sh
compare-wispr start dictation   # or: start meeting
compare-wispr stop
compare-wispr toggle            # stop if a run is live, else start dictation
```

OwO Macros binds ⌘O ×2 to `compare-wispr toggle`. It finds the command in `$OWO_COMPARE_WISPR`, then `PATH`, then `OwO Speak.app/Contents/Resources/scripts/compare-wispr`, which `scripts/bundle-app.sh` installs. From a checkout, run `scripts/compare-wispr/compare-wispr`.

Each command prints one JSON object. On failure it prints `{"error", "kind"}` on stderr and exits 1.

## What a run does

- **start:** makes `~/.owo/products/speak/compare/<UTC timestamp>-<mode>/` (0700), turns Speak's `speak.auto_paste` off so text doesn't land twice, starts `ffmpeg` on the default mic, starts Speak (`dictation_start` or `meeting_start`), then toggles Wispr hands-free on.
- **stop:** toggles Wispr off, stops `ffmpeg`, stops Speak and reads its record, puts auto-paste back, then reads Wispr's History rows from 2 s before start to stop (waiting up to 20 s for Wispr to write them).
- **On failure:** stops whatever had started, puts auto-paste back, still writes `index.md` with the error, and exits 1.

Run state lives in `~/.owo/products/speak/compare/run.json`, so `stop` and `toggle` work from a hotkey with no terminal open. If a run crashed, `compare-wispr stop` cleans it up.

## The run folder

```
20261215T171400Z-dictation/
  audio.wav            16 kHz mono, default mic
  ffmpeg.log
  owo-speak-raw.json   Speak's dictation_read / meeting_read result
  wispr-raw.json       the Wispr adapter's read output
  index.md             times, mic, versions, host, both transcripts, word diff, word error rate
```

The word error rate is Speak measured against Wispr's raw `asrText`, after lowercasing and dropping punctuation.

## Meeting mode

Meeting mode uses Wispr's hands-free toggle too, not its meeting recorder. The recorder shortcut (⌥M) only opens a window that needs a click to start, and its output (`meetings/<uuid>/refined.ndjson`) isn't read by the adapter yet.

## Needs

- `ffmpeg` on `PATH` (`brew install ffmpeg`). OwO Macros runs scripts with `zsh -lc`, so Homebrew's PATH loads.
- Microphone access for the app that runs it (your terminal, or OwO Macros).
- Accessibility access for the same app, so the Wispr adapter can post Wispr's shortcut. See `wispr.py` and `docs/wispr-flow-store.md`.
- `owod` running, with OwO Speak connected.

## Test

```sh
python3 -m unittest discover -s scripts/compare-wispr
```

No mic, Wispr or `owod` needed.
