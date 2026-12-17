# compare-wispr

Records one stretch of speech with OwO Speak and Wispr Flow at the same time, and puts the audio, both raw outputs and a side-by-side `index.md` in one folder.

## Run it

```sh
compare-wispr start             # dictation; or: start meeting
compare-wispr stop
compare-wispr status            # is a run active?
compare-wispr toggle            # stop if a run is live, else start dictation
```

| Command | Exit 0 | Exit 3 | Exit 1 |
|---|---|---|---|
| `start [dictation\|meeting]` | run started, or a run was already active (prints `"already_running": true`, changes nothing) | - | start failed; whatever started is stopped and `index.md` holds the error |
| `stop` | run stopped and its folder written | no active run; touches nothing | stopped, but a step failed; see `index.md` |
| `status` | a run is active (prints its folder, mode and start) | no active run | `run.json` is unreadable |
| `toggle` | started or stopped | - | as `start` / `stop` |

Output is one JSON object on stdout. Errors (exit 1) print `{"error", "kind"}` on stderr.

Runs go under `~/Documents/owo-compare/`, or `$OWO_COMPARE_DIR` when set. OwO Macros runs the command with `zsh -lc`, so set `OWO_COMPARE_DIR` in `~/.zshenv` or `~/.zprofile`, not `~/.zshrc`. Live-run state is the file `run.json` in that root. It exists only while a run is active, and a run counts as active while it exists, even if ffmpeg died: `stop` is what cleans a broken run up. `compare-wispr` is a POSIX sh script that answers `status` itself by checking that file, with no Python, no owod and no Wispr: 8.2 ms median and 13.2 ms max over 50 runs on an M-series Mac, and a test holds it under 20 ms. OwO Macros calls it on every ⌘O with a 100 ms timeout. Every other command runs `runner.py` with `python3`.

OwO Macros finds the command in `$OWO_COMPARE_WISPR`, then `PATH`, then `OwO Speak.app/Contents/Resources/scripts/compare-wispr`, which `scripts/bundle-app.sh` and `scripts/build-release-app.sh` install. The planned hotkey: ⌘O ×2 runs `start`, and a single ⌘O runs `status` first, then `stop` when it exits 0, and otherwise passes ⌘O on to the app. From a checkout, run `scripts/compare-wispr/compare-wispr`.

## What a run does

- **start:** makes `<root>/<UTC timestamp>-<mode>/` (0700), turns Speak's `speak.auto_paste` off so text doesn't land twice, starts `ffmpeg` on the default mic, starts Speak (`dictation_start` or `meeting_start`), then toggles Wispr hands-free on.
- **stop:** toggles Wispr off, stops `ffmpeg`, stops Speak and reads its record, puts auto-paste back, then reads Wispr's History rows from 2 s before start to stop (waiting up to 20 s for Wispr to write them).
- **On failure:** stops whatever had started, puts auto-paste back, still writes `index.md` with the error, and exits 1. A failed meeting start stops Speak's meeting, which leaves a short meeting record in Speak.
- **Auto-paste:** reads `speak.auto_paste` via `owo config get` (defaulting to `true` when unset), sets it to `false` if it was on, and restores it to `true` on stop or failure unless it was changed away from `false` mid-run. If Speak is still transcribing 10 minutes after stop, auto-paste stays off (it would paste into the focused app) and `index.md` says to turn it back on.
- **Long transcriptions:** owod caps one call at 30 s. When Speak's stop takes longer, the runner waits for Speak to go idle and takes the newest record written since the run started.

Run state lives in `<root>/run.json`, so `stop` and `toggle` work from a hotkey with no terminal open. If a run crashed, `compare-wispr stop` cleans it up.

## The run folder

```
20261215T171400Z-dictation/
  audio.wav            16 kHz mono, default mic
  ffmpeg.log
  owo-speak-raw.json   Speak's dictation_read / meeting_read result
  wispr-raw.json       the Wispr adapter's read output
  index.md             times, mic, versions, Speak commit, host, both transcripts, word diff, word error rate
```

The word error rate is Speak measured against Wispr's raw `asrText`, after lowercasing and dropping punctuation.

## Who pastes

Only one tool pastes into the focused text field during a run, and it's Wispr: Wispr has no setting to stop pasting. Speak's auto-paste is off for the whole run and restored on stop and on every failure path. The runner and OwO Macros never paste. `index.md` records `paste_source | wispr`. When Speak replaces Wispr later, Speak becomes the paster and Wispr leaves the loop.

## Meeting mode

Meeting mode uses Wispr's hands-free toggle too, not its meeting recorder. The recorder shortcut (⌥M) only opens a window that needs a click to start, and its output (`meetings/<uuid>/refined.ndjson`) isn't read by the adapter yet.

## Needs

- `ffmpeg` on `PATH` (`brew install ffmpeg`). OwO Macros runs scripts with `zsh -lc`, so Homebrew's PATH loads.
- Microphone access for the app that runs it (your terminal, or OwO Macros).
- Accessibility access for the same app, so the Wispr adapter can post Wispr's shortcut. See `wispr.py` and `docs/wispr-flow-store.md`.
- Signed `owo` CLI (`$OWO_BIN`, `PATH`, `~/.local/bin/owo`, or `~/.owo/global/releases/current/owo`) and `owod` running, with OwO Speak connected.

## Test

```sh
python3 -m unittest discover -s scripts/compare-wispr
```

No mic, Wispr or `owod` needed.
