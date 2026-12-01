- **One shader generator, and CI notices a stale DXIL header.**
  `scripts/compile-shaders.py` replaces `compile-gpubw-shader.sh` and
  `compile-gpugemv-shader.sh`; the 28 targets are rows in
  `shaders/targets.json`. Every `shaders/generated/*_dxil.h` now carries a
  `Source-SHA256` of its HLSL source, includes and dxc arguments (comments and
  blank runs ignored), and `--check` (run by `check-coherence.py`, no dxc
  needed) fails on a source changed without regenerating, a header with no
  row, or a row with no header. dxc is pinned as `DXC_VERSION` in
  `.github/tool-versions.conf` and another release is refused. No shader was
  recompiled: the DXIL bytes are unchanged, only the header comments are.
  Ten headers' whole-file hashes recorded in
  `docs/audit/excellence/execution-2026-11-08/prefill-campaign-protocol.json`
  and `docs/research/evidence/2026-11-16-c4-performance/manifest.json` refer
  to their pinned commits and differ at HEAD although the DXIL bytes are
  identical.
