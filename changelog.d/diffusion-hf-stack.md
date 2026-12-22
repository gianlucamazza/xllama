- **The SD-Turbo export toolchain moves to transformers 5.27, diffusers 0.43 and
  huggingface_hub 2.8.** The exported fp32 model gives the same outputs and
  images as with the previous pins (ADR 0003). `export_sd_turbo.sh` keeps Hub
  kernels off.
