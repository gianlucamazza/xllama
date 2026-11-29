# Windows WARP full-model logit control, 2026-11-28

**FAIL under the frozen ADR 0010 distribution criterion.** Windows WARP and
both CPU arms selected the same top token at all 136 positions. The Windows
and Linux CPU arms produced byte-identical logits. WARP's mean KL divergence
from Windows CPU was 4.1439898448810744e-16. A positive divergence exceeds
the declared limit of twice the measured CPU spread when that spread is zero.
[Hosted comparison](https://github.com/gianlucamazza/xllama/actions/runs/46148682179/job/140991119082) ·
[Original verdict](verdict.json) · [Measurement receipt](receipt.json)

| Phase                 | Model calls per arm | Positions per arm | WARP graph calls | WARP submissions | WARP dispatches |
| --------------------- | ------------------: | ----------------: | ---------------: | ---------------: | --------------: |
| Prefill               |                   8 |                96 |               16 |               16 |              16 |
| Teacher-forced decode |                  40 |                40 |               80 |               80 |              80 |

The fixture has a Q4_0 FFN gate and Q4_0 output matrix. Each WARP model call
completed two dispatches. Both CPU arms recorded zero D3D12 dispatches.
Of the 2,584 WARP logits, 765 differ from Windows CPU. The maximum absolute
difference was 2.384185791015625e-7 and the largest per-row NMSE was
1.2430074553242226e-14. Every row retained all ten CPU top-ten tokens.
These output captures establish the distribution failure. Locating its
source in either matrix would require same-operand intermediate measurements.
[Windows capture](https://github.com/gianlucamazza/xllama/actions/runs/46148682179/job/140990235577) ·
[Linux capture](https://github.com/gianlucamazza/xllama/actions/runs/46148682179/job/140990235776)

Every prompt had positive WARP KL and zero CPU-reference KL, so every one of
the 2,000 prompt bootstrap samples had positive-infinite ratio. The comparator
printed an infinite point estimate and a NaN confidence bound. NumPy's default
linear quantile interpolated between infinities. The extended-real 95th
percentile is also positive infinity and exceeds the limit of 2. The original
strict JSON encodes both nonfinite numbers as `null`. The top-token deficit
and its upper confidence bound were both zero. The declared margin was 0.01.
[Frozen declaration](../../../../tests/windows/d3d12-model/declaration.json) ·
[ADR 0010](../../../adr/0010-logit-parity-reference-spread.md)

## Replay

The [original artifact](captures.zip) contains the three sets of F32 rows,
their sidecars, phase counters, 408 row hashes and metrics, and the hosted
verdict. Its SHA-256 is
`a5772b235baf1c26388f431c6e94d562cf0094228b9e1fbf1a57349394f6b7c5`.
From the repository root, using Python 3.12 and NumPy 2.3.5, these commands
reproduce the row metrics and confirm the expected failing exit status.

```bash
set -eu
evidence=docs/research/evidence/2026-11-28-warp-model-logits
declaration=tests/windows/d3d12-model/declaration.json
dest=$(mktemp -d)
python -m zipfile -e "$evidence/captures.zip" "$dest"
cp "$dest/row-metrics.csv" "$dest/hosted-metrics.csv"
python tests/windows/d3d12-model/report.py "$dest" "$declaration"
cmp "$dest/row-metrics.csv" "$dest/hosted-metrics.csv"
status=0
python scripts/control-parity.py distribution --declaration "$declaration" \
  --cpu-console "$dest/windows-cpu" --cpu-host "$dest/linux-cpu" \
  --gpu "$dest/windows-warp" --json-out "$dest/replay.json" || status=$?
test "$status" -eq 1
cmp "$evidence/verdict.json" "$dest/replay.json"
```
