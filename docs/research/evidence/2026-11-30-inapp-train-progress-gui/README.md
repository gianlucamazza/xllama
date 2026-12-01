# In-app training progress on the Series S, 2026-11-30

What **Train on my feedback** shows while it runs and when it ends, on a console, for the change that made
the progress bar determinate and the status line name the phase (`docs/training-architecture.md` §11).

## Setup

- **Packages:** two builds of the pull request branch, each installed in place.
  - `xllama_1.12.0.3100_x64.msix`, SHA-256
    `55dfd4b773537e9acfe8dd8cde74d42f1f3ad94db80fa432e5ca6515582a82c8`, build-uwp run 46520278218, built from
    16ae422c. Runs 1 to 3.
  - `xllama_1.12.0.3111_x64.msix`, SHA-256
    `e72eded76f810407af186f530131100d5a2b09d52981fff3f0049f84d73ceace`, build-uwp run 46534227891, built from
    b113681a, which keeps the outcome on screen after the model load. Run 4.
- **Base model:** SmolLM2-360M f16 at `LocalState\training\base-f16.gguf`, uploaded by the gate and removed
  after it.
- **Commands:** `scripts/validate-console-training.sh inapp-train` and `inapp-train-cancel`, from the pull
  request branch. Each run trains on the one `like` sample it rates.
- **Capture:** one Device Portal screenshot and one `GET /v1/training/status` every 2 to 8 s during each run.

## Result

| Run | Mode                 | Package | Started (UTC)  | Gate | Retention      | Wall  | Peak working set |
| --- | -------------------- | ------- | -------------- | ---- | -------------- | ----- | ---------------- |
| 1   | `inapp-train`        | 3100    | 11-30 22:49:37 | PASS | 1.680 to 1.820 | 233 s | 1255 MB          |
| 2   | `inapp-train-cancel` | 3100    | 11-30 22:55:06 | PASS | not reached    | 67 s  | 1161 MB          |
| 3   | `inapp-train`        | 3100    | 11-30 22:57:56 | PASS | 1.680 to 1.795 | 227 s | 1254 MB          |
| 4   | `inapp-train`        | 3111    | 11-30 23:55:28 | PASS | 1.680 to 1.811 | 227 s | 1249 MB          |

One run each; the full runs differ because each trains on the reply the chat model gave in that run.

## Screenshots

The console address is redacted.

| File                                 | Run | What it shows                                                                                                           |
| ------------------------------------ | --- | ----------------------------------------------------------------------------------------------------------------------- |
| `1-measuring-before-training.png`    | 1   | Retention base stage: "Measuring the model before training… · 0:23 elapsed", bar at 5 %, prompt box off with its notice |
| `2-training-epoch-2.png`             | 1   | Train stage: epoch 2/8, batch 2/2, loss 0.74, 1:37 elapsed, about 3 min left; the line wraps to two rows                |
| `3-checking-what-it-remembers.png`   | 1   | Retention check stage at 3:48, bar at 85 %                                                                              |
| `4-stopping-after-this-epoch.png`    | 2   | After the stop request: "Stopping after this epoch…", Cancel disabled, bar frozen                                       |
| `5-training-cancelled.png`           | 2   | "Training cancelled. Nothing was changed.", prompt box and Run back                                                     |
| `6-published-outcome-after-load.png` | 4   | The published model loaded: model name `personalized`, status "Personalized model ready · retention +0.13 (limit 1.5)"  |

## What the runs changed in the code

- On 3100 the outcome sentence was on screen for under three seconds: the load of the published model replaced
  it with a bare "Ready" (run 3, seen in the captures and not kept here). The app now ends that load on the
  outcome sentence; screenshot 6 is that fix on 3111.
- The gate's cleanup removed `result.done` but not `progress.json`, so `GET /v1/training/status` answered
  `running` on an idle console after run 3. The cleanup now removes it, and the route answered `idle` after
  run 4.

## Not shown

- The "Saving the personalized model…" stage: it lasted under three seconds, between two captures.
- The Like / Dislike / Correct buttons disabled during a run: the only reply in the chat already had its
  feedback recorded, so it shows no buttons.
- A run the retention gate refuses, and a failed publication, on a console. Both are covered by host tests of
  the wording only.

## Files

- The six screenshots above.
- The gate logs of the four runs and the `lan-status.log` capture were not committed: this host's global
  git ignore excluded `*.log`, so `git add` dropped them silently (fixed for evidence directories by #991).
  The run directory no longer exists, so they cannot be added now. The Result table and the two code
  changes above are what those logs recorded; they are not independently reproducible from this folder.
