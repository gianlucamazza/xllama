- **The host training toolchain moves to transformers 5.27, PEFT 0.22 and
  huggingface-hub 2.x.** The new lock has no known advisory; the old one had 30,
  all in filelock. The SmolLM2 recipe was requalified on the host at the bounds
  of 2026-11-08 (ADR 0009). `run_job.sh` keeps Hub kernels off.
