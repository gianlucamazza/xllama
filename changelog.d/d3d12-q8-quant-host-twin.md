- **Independent q8_0/q8_K host twin for the GPU activation quantizer (Refs
  #753).** `d3d12_q8_quant.h` reconstructs the console CPU reference (AVX2
  `quantize_row_q8_0`, `quantize_row_q8_K_ref`) with integer correctly-rounded
  division and fp16 conversion so a later kernel can match it byte for byte.
  Independent implementation; prior art: Chorss's GPU quantizer (see
  `docs/community-forks.md`). Host only: no kernel, knob, default or backend
  path.
