- **LFM2 2.6B and LFM3 1.7B run on the GPU by default in Developer Mode.**
  Both catalogue entries now offload every layer to the d3d12 backend
  (`gpu_layers` 99), after their ADR 0010 controls and the paired Series S
  speed rule preregistered on #704 passed (rows E12 and E14 of the GPU
  acceleration report). The Store edition does not list GPU entries and is
  unchanged. Granite 4.2 3B, Qwen3 1.7B and Qwen2.5 Coder 1.5B stay on the CPU.
