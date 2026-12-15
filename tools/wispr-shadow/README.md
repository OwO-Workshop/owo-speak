# OwO Speak + Wispr Flow Dual Shadow-Recording Harness

Strictly opt-in, zero-overhead harness for collecting paired training folders from multiple Macs:

```
<shadow_dir>/<YYYYMMDDTHHMMSSZ>-<host_short>-<8hex>/
├── audio.wav            # 16-bit PCM WAV captured directly by OwO Speak (0600)
├── speak_raw.txt        # Pre-snippet raw ASR text from OwO Speak (0600)
├── speak_meta.json      # OwO Speak capture metadata & ASR error if any (0600)
├── wispr_raw.txt        # Wispr Flow raw ASR text read-only from flow.sqlite (0600)
├── wispr_formatted.txt  # Wispr Flow formatted text read-only from flow.sqlite (0600)
└── meta.json            # Merged run metadata (host, frontmost_app, timings, speak, wispr_source)
```

Normal dictation is 100% untouched. Shadow mode activates **only** when both:
1. A destination directory is opted in (`OWO_SPEAK_SHADOW_DIR` or `0600` `$OWO_HOME/products/speak/.shadow-dir`), **and**
2. `dictation_start` receives `active_target=shadow:<slug>`.

During `shadow:*` runs, `OwO Speak.app` skips clipboard and `Cmd+V` delivery so Wispr Flow remains the sole paster.

## 1-Minute Setup (Run on Each Mac)

1. **Enable shadow capture** (picked up live by `launchd`-started `OwO Speak.app` — no relaunch needed):
   ```sh
   ./tools/wispr-shadow/owo-shadow-record enable ~/Documents/owo-speak-shadow
   ```
2. **Match Wispr Flow's hands-free toggle hotkey** (default: `Option+Space`):
   - In Wispr Flow settings, set hands-free dictation toggle to `Option+Space`, **or** override via env vars:
     ```sh
     export WISPR_TOGGLE_MODS=option
     export WISPR_TOGGLE_KEY=space
     ```
   - Grant Accessibility permission to your terminal / `owo-macros` host so Quartz `CGEvent` can trigger Wispr Flow.
3. **Install a global toggle hotkey** via `owo-macros` (detached with `&!` so the macro queue never blocks):
   ```sh
   # Recommended (avoids ⌘O conflicts):
   ./tools/wispr-shadow/owo-shadow-record install-macro --hotkey cmd+shift+o:single_tap

   # Optional alternative (warns about ⌘O double-tap conflicts):
   ./tools/wispr-shadow/owo-shadow-record install-macro --hotkey cmd+o:double_tap
   ```

## Recording & Multi-Mac Sync

- Press your toggle hotkey (or run `./tools/wispr-shadow/owo-shadow-record toggle`) to start both OwO Speak and Wispr Flow; press again to stop and write the paired folder.
- Check status anytime: `./tools/wispr-shadow/owo-shadow-record status`
- Folder names include UTC timestamp + short hostname + 8 random hex chars (`<YYYYMMDDTHHMMSSZ>-<host_short>-<8hex>`), so folders from multiple Macs sync cleanly with zero collisions:
  ```sh
  rsync -av ~/Documents/owo-speak-shadow/ <target-host>:~/Documents/owo-speak-shadow/
  ```

## Full Rip-Out (3 Commands)

1. Remove the macro binding and opt-in pointer file:
   ```sh
   ./tools/wispr-shadow/owo-shadow-record uninstall-macro && ./tools/wispr-shadow/owo-shadow-record disable
   ```
2. Delete the self-contained harness directory:
   ```sh
   rm -rf tools/wispr-shadow
   ```
3. Revert the tiny Swift hook commit (`ShadowCapture.swift`, 2 lines in `SpeakController.swift`, 1 line in `main.swift`):
   ```sh
   git revert <commit-sha>
   ```
