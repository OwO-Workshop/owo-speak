# Speak menu bar

The 16 pt voice waveform shows the current Speak state in both native and biome modes.

| What you see | Meaning |
| --- | --- |
| Five rounded strokes | Ready, or no active recording |
| Accent dot | Listening for dictation |
| Red dot and timer | Recording a meeting. Reduce Motion keeps the dot steady. |

Click the waveform to toggle Studio. Right-click for dictation, meetings, Open OwO Speak and Quit.
The waveform displays state only. The existing dictation and meeting handlers send actions via OwO Control.

Run `swift test --filter SpeakStudioAndMenuBarTests` on macOS to check the rendered waveform at 1× and 2×, menu labels and the Studio toggle.
