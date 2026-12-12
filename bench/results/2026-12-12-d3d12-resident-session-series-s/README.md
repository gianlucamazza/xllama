# Series S persistent Flash Attention KV

Refs #754 and #1241. [Signed Developer Mode package 1.13.0.3964](https://github.com/gianlucamazza/xllama/actions/runs/48930738515),
source `d97b6407cf4ae8441eaea6fe4bb5d84944145741`, ran on the Series S. The model was the same LFM2.5-1.2B
Instruct QAD-Q4_0 from the [headless ADR 0010 control](../../../docs/research/evidence/2026-12-12-d3d12-resident-flash-distribution/README.md).
The driver enabled the qualified D3D12 operators in both arms. It varied only
the persistent resident-KV opt-in and restored LocalState afterward.

- **UI snapshot restoration.** Both arms passed the conversation switch gate.
  Cold prefill was 551 tokens and returning prefill was 19 tokens in each arm.
  The original prefill took 2.114 s with CPU KV and 2.117 s with resident KV.
  Resident placement and GPU Flash Attention dispatches appear in the enabled
  trace.
- **LAN reuse and live toggle.** Both chat arms reused 21 of 29 prompt tokens.
  The driver enabled the operator flag while the LAN server stayed running. The
  next chat request created a session with resident D3D12 context and actual
  decode dispatches.
- **LAN context replacement.** Requests at 1,024 and 2,048 context returned
  eight tokens each. The model listing confirmed the active context. The
  allocations reported 12,746,752 and 25,329,664 D3D12 context bytes with
  process working-set samples of 895 and 908 MiB after context creation.
- **LAN disconnect.** The original curl deadline test recovered through HTTP 200
  after 4 s on the plain stream and 5 s on the buffered tool stream. The plain
  stream logged cancellation. The tool proposal finished within 7.5 s, before
  a second 5 s keepalive could observe that graceful close. In the follow-up,
  the client received the opening event and reset the connection at the 3 s request deadline.
  Both routes logged `aborted (client disconnected)` and the next request
  completed after 2.369 s (plain) and 2.378 s (tool).

## LAN latency diagnostic

The network client recorded the first visible content on three matching long
prompts with warmed sessions. The first request for each prompt had a median
of 3,746.560 ms with CPU KV and 3,748.385 ms with resident KV. The observations
are ordered CPU KV then resident KV. The remaining requests for each prompt
measure the warm repeated-prefix behavior. All requests and errors are retained
in [lan-timing.json](lan-timing.json).

The lifecycle result covers opt-in use on one model and device. The client
measurements and in-app prefill samples are diagnostic. Full product
performance qualification still needs matched UI and LAN timing, peak memory
and device budget during context replacement, plus the required SKU coverage.
