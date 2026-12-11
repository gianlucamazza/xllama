- **Q8_0 models can run their matmuls on the GPU.** The D3D12 backend gains a
  Q8_0 MMV kernel (from raze-raptor's community segment work), gated by its
  own optional pipeline bit like Q5_K and the IQ types: if its pipelines fail
  to create, Q8_0 stays on the CPU and nothing else changes. Q8_0 models are
  judged against the CPU under the ADR 0010 parity rules; the #753 segment
  knob-off baseline is unchanged for other models (#753).
