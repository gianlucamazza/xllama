# The Lantern Gate

A single offline courtyard quest for Windows x64. Mara can answer three
questions per quest stage using a local instruction GGUF or authored lines.
The game uses Windows Direct2D, DirectWrite and XInput. No model is bundled
or downloaded.

## Play

Keep the extracted files together. Double-click `Play.cmd` for scripted
dialogue or drop one local instruction GGUF onto it for CPU generation.
The build uses the Microsoft Visual C++ x64 runtime. In PowerShell, choose
one of these commands, substituting your model path.

```powershell
.\xllama-lantern-gate.exe --standalone
.\xllama-lantern-gate.exe --standalone --model "C:\Models\LFM2.5-350M-QAD-Q4_0.gguf"
```

Omit `--standalone` to test Gaming Runtime initialization with Gaming Services.
Both launch modes support local generation. The first question loads the
model. Move away or close the dialogue to interrupt Mara. Return to ask a
new question. Replay clears the conversation while keeping the model resident.

The panel distinguishes local generation from scripted replies. A missing,
unloadable or busy model, empty response or 90-second deadline selects the
authored line. Large models may take time to finish loading after cancellation.
Generated directions can be wrong. The objective and inventory always reflect
the actual quest, and only the player can pick up the key or open the gate.

| Action                    | Keyboard       | First Xbox controller |
| ------------------------- | -------------- | --------------------- |
| Walk                      | WASD or arrows | Left stick            |
| Interact, confirm, replay | E or Enter     | A                     |
| Choose a question         | Up or Down     | D-pad up or down      |
| Close a conversation      | Esc            | B                     |

Approach Mara beside the north gate. Ask about the key or try to persuade
her to let you through. Close the dialogue, search beside the blue lantern
and interact to take the key. Return north, interact at the lock, then
walk through the opening. Confirm again to replay. Close the window to quit.

## Build and verify

Use the repository's GDK PC configuration. Build the game target from the
repository root with the Visual Studio generator.

```powershell
cmake --build build/gdk-pc --config Release --target xllama-lantern-gate --parallel
.\build\gdk-pc\lantern-gate\Release\xllama-lantern-gate.exe --standalone
```

The smoke executable has its own output directory and configuration.
Run the portable input and quest tests from a Linux test build with
`build/linux-test/tests/xllama-tests --test-case='lantern gate*'`.

For a repeatable keyboard check, tap and release each key. From spawn,
press W seven times, D once, E twice and Esc. Press A, W, E and Esc to check
the lock. Press S four times, A twice and E to pick up the key. Press D twice,
W four times, E and W to leave. Press Enter to verify the reset.

## Local checks

With the Linux test preset, run `ctest --test-dir build/linux-test -R lantern-route`
for two scripted playthroughs. To review a local model, run
`build/linux-test/tests/lantern-review /path/to/model.gguf`. This prints the
quest state, question, authored line and actual reply for manual comparison.
A failed checkpoint or model fallback exits with a nonzero status. A successful
exit verifies progression only. Review the words separately.

On PC, add `--trace` to either launch command to save `lantern-<run>.csv`
in the working directory on normal exit. The game buffers events in memory.
No prompts, replies or paths go into this file. Check the final `dropped`
count before using a run. Memory is the process peak working set in MB.

- Use `frame_us` values for intervals between successful Direct2D draws.
  Focus loss, minimization and target recreation break the interval series.
- Group events by run and turn. Subtract `accepted` from `first_visible`
  for time to the first drawn model text. Require `completed` for success.
  A preview can precede a failure. Scripted answers and busy refusals use
  turn zero.
- Compare `cancel` to `cancel_hidden` for the first subsequent draw without
  that reply, even when no preview appeared. Compare it to `worker_finished`
  for publication of the terminal update and `worker_released` for its
  consumption. Use timestamps in microseconds, since publication is logged
  at poll time. A window close can end polling before either event appears.
