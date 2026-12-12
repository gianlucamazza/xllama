# Series S resident Flash KV budget refusal

Refs #754 and #1239. Series S ran the [signed unified package
1.13.0.3960](https://github.com/gianlucamazza/xllama/actions/runs/48927721129)
from `531aadf68be92bf0fe4b60a57f7fcf5e2d87f39b`, installed in place. The shader payload check passed. The
model and decode settings matched the [value-stripe
campaign](../2026-12-12-d3d12-flash-value-stripes-series-s/README.md).
The paired harness kept one measured run per arm after a warmup.

The first arm allocated 24 MiB of D3D12-hosted F16 KV and dispatched Flash
Attention. The second arm applied the 1 MiB diagnostic cap to the budget
used for admission. The log recorded 678 MiB in use and a
165 MiB dry-run device charge for context and compute. It refused resident
placement, allocated 24 MiB of CPU KV, and finished with zero GPU Flash
Attention dispatches. GPU weight placement continued.

The driver set the cap to zero before the recovery pair. Both recovery arms
completed with D3D12-hosted KV and GPU Flash Attention dispatches. The driver
then restored the original console settings. The cap exercises refusal at
admission time. This receipt covers new headless requests and their fallback.
Persistent context reuse, cancellation and product routing remain in #754.
