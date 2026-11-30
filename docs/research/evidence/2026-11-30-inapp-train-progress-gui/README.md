# In-app training progress on the Series S, 2026-11-30

What **Train on my feedback** shows while it runs and when it ends, on a console, for the change that made
the progress bar determinate and the status line name the phase (`docs/training-architecture.md` §11).

## Setup

- **Package:** `xllama_1.12.0.3100_x64.msix`, SHA-256
  `55dfd4b773537e9acfe8dd8cde74d42f1f3ad94db80fa432e5ca6515582a82c8`, build-uwp run 46520278218, built from
  16ae422c (the pull request head at the time). Installed in place over 1.12.0.3097; package full name
  `GianlucaMazza.xllama_1.12.0.3100_x64__pj67f1fcj4n14`.
- **Base model:** SmolLM2-360M f16 at `LocalState\training\base-f16.gguf`, uploaded by the gate and removed
  after it.
- **Commands:** `scripts/validate-console-training.sh inapp-train` twice and `inapp-train-cancel` once, from
  the pull request branch. Each run trains on the one `like` sample it rates.
- **Capture:** one Device Portal screenshot and one `GET /v1/training/status` every 3 to 8 s during each run.

## Result

| Run                  | Started (UTC) | Gate | Retention      | Wall  | Peak working set |
| -------------------- | ------------- | ---- | -------------- | ----- | ---------------- |
| `inapp-train`        | 22:49:37      | PASS | 1.680 to 1.820 | 233 s | 1255 MB          |
| `inapp-train-cancel` | 22:55:06      | PASS | not reached    | 67 s  | 1161 MB          |
| `inapp-train`        | 22:57:56      | PASS | 1.680 to 1.795 | 227 s | 1254 MB          |

One run each; the two full runs differ because each trains on the reply the chat model gave in that run.

## Screenshots

| File                               | Run    | What it shows                                                                                                           |
| ---------------------------------- | ------ | ----------------------------------------------------------------------------------------------------------------------- |
| `1-measuring-before-training.png`  | first  | Retention base stage: "Measuring the model before training… · 0:23 elapsed", bar at 5 %, prompt box off with its notice |
| `2-training-epoch-2.png`           | first  | Train stage: epoch 2/8, batch 2/2, loss 0.74, 1:37 elapsed, about 3 min left; the line wraps to two rows                |
| `3-checking-what-it-remembers.png` | first  | Retention check stage at 3:48, bar at 85 %                                                                              |
| `4-stopping-after-this-epoch.png`  | cancel | After the stop request: "Stopping after this epoch…", Cancel disabled, bar frozen                                       |
| `5-training-cancelled.png`         | cancel | "Training cancelled. Nothing was changed.", prompt box and Run back                                                     |
| `6-published-model-loaded.png`     | second | The published model loaded: model name `personalized`, status "Ready"                                                   |

## What the run changed in the code

- The last frame shows a bare "Ready". The outcome sentence (`Personalized model ready · retention +0.11
(limit 1.5)`, as the LAN status reports it) was on screen for under three seconds: the load of the published
  model replaced it. The app now ends that load on the outcome sentence. That fix was made after these runs and
  is **not** shown here.
- The gate's cleanup removed `result.done` but not `progress.json`, so `GET /v1/training/status` answered
  `running` on an idle console. The cleanup now removes it.

## Not shown

- The "Saving the personalized model…" stage: it lasted under three seconds, between two captures.
- The Like / Dislike / Correct buttons disabled during a run: the only reply in the chat already had its
  feedback recorded, so it shows no buttons.
- A run the retention gate refuses, and a failed publication, on a console. Both are covered by host tests of
  the wording only.

## Files

- `gate-inapp-train-1.log`, `gate-inapp-train-2.log`, `gate-inapp-train-cancel.log`: the gate output, console
  paths redacted.
- `lan-status.log`: `GET /v1/training/status` during the first run, about every 25 s, then the status after
  the cancelled run and after the second full run.
