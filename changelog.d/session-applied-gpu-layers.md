- **The debug dashboard shows the GPU layers the model loaded with.** It used
  to show the catalogue's request, so a GGUF that fell back to the CPU still
  read 99. The row is now `gpu layers`, with the request next to it when the two
  differ (`0 (requested 99)`). `Session::gpu_layers()` reports the applied count
  and every session turn sets `InferenceResult::gpu_layers`, as the one-shot
  path already did.
