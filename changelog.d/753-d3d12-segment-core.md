- **The D3D12 segment core (#753).** With `d3d12-segment.txt` = `1`, the
  backend now runs RMS_NORM, ADD/MUL and the SWIGLU/GEGLU gated activations
  on the GPU between a layer's matmuls, and quantizes a matmul input the same
  batch wrote on the GPU instead of flushing to the CPU, so a layer's chain
  stays in one submission. Barriers become range-tracked in segment mode.
  The knob stays off by default; knob-off behaviour is unchanged, and
  attention and the KV writes remain on the CPU until #754.
