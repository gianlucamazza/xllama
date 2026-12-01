- **Chat turns report their D3D12 work.** A GGUF session turn with layers on
  the GPU now logs the `[xllama] d3d12-phase` lines and fills
  `InferenceResult::d3d12_prefill` and `d3d12_decode`, which only the headless
  bench path did. The debug dashboard shows the dispatches and submissions of
  the last chat turn. Both paths take the counters through one bracket
  (`D3d12PhaseMeter`); bench CSV rows and the LAN API responses are unchanged
  (#833).
