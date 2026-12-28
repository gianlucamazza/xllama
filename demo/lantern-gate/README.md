# The Lantern Gate

A single offline courtyard quest for Windows x64. Mara has three authored
answers per quest stage. The demo needs no network, model or account for
standalone play. The game uses Windows Direct2D, DirectWrite and XInput.

## Play

Keep the executable, configuration and logos together. From the extracted
folder run the following command in PowerShell. The build uses the Microsoft
Visual C++ x64 runtime.

```powershell
.\xllama-lantern-gate.exe --standalone
```

Omit `--standalone` to test Gaming Runtime initialization with Gaming Services.
Both modes play the same scripted scene.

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
