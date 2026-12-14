# 2026-12-10-settings-token-series-s

A console check on Xbox Series S (Developer Mode), 2026-12-10, of the LAN API
token buttons in Settings (#1195, PR #1202).

## Package

`xllama_1.13.0.3849_x64.msix`, build-uwp run 48475268727 (run number 3849),
branch `feat/api-token-settings` at 2a6d92b9. It was installed in place over
1.13.0.3833. Afterwards main 1.13.0.3850 (run 48475339425) went back on.

The owner LocalState files were identical by sha256 before the check and after
main went back on: 44 files (chats, training samples and job, settings, model,
`api.flag`, `prompt.txt`, the last generated image). The LocalState listing
matched the one taken before the slot, and `api-token.txt` was absent.

## Results

| File                                                 | Check                                                   | Result |
| ---------------------------------------------------- | ------------------------------------------------------- | ------ |
| [`settings-token.txt`](settings-token.txt)           | `MODEL=lfm25-350m validate-api.sh settings-token`       | PASS   |
| [`console-log-excerpt.txt`](console-log-excerpt.txt) | The run's lines from `xllama.log` (`deploy.sh get-log`) | —      |

The check drives the autopilot `api_token` op, which calls the same functions
as **Make a token** and **Remove token**. Between steps the autopilot waits on a
`mark` while the host sends its requests. The app was not restarted between
steps, so every change reached the running listener through
`api::reload_token`.

1. **Make a token.** The token read back from `api-token.txt` is 8 groups of 4
   Crockford base32 characters. `/health` reports `token_required: true`.
   `GET /api/catalog` returned 401 without a token and 200 with the token.
2. **New token.** The token differs from the first. The first token returned
   401 and the new one 200.
3. **Remove token.** `api-token.txt` is gone and `/health` reports
   `token_required: false`. `GET /api/catalog` returned 200 without a token and
   200 with the old token.

The log gives the policy as the token's length (`on (39-character token)`),
never the token. Neither file here contains a token.

The script that ran is the one at 2a6d92b9. After review, the mode was
changed in three ways; it was not run again on the console:

- the Device Portal requests are bounded;
- "api-token.txt is gone" is confirmed from the LocalState listing, not from
  a failed fetch;
- Remove is enabled for a file that is not yet applied.

**Not covered.** A pad press on the buttons, and the panel itself on screen.
The run's `show_pane` frame shows the top of Settings, and the token panel is
below it, so the frame is not kept here.
