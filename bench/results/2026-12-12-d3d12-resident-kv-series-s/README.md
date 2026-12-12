# Series S resident Flash Attention KV diagnostic

Refs #754 and #1233. The [signed unified UWP package](https://github.com/gianlucamazza/xllama/actions/runs/48914437399) was `1.13.0.3947` from commit `d9c5e748aaf0fd74b5e1764b738bd4fa426fb1cc`. The console used the catalogue LFM2.5-1.2B Instruct QAD-Q4_0, with 957 prompt and 128 generated tokens, context 2048, microbatch 512, six threads, 99 requested GPU layers and greedy sampling. Bias ADD, segment, GPU quantization, SwiGLU, and the Flash Attention pipeline were enabled in both arms. Dispatch timing was disabled. Arm A kept CPU KV, and arm B requested D3D12-resident KV.

The single pair discarded one warmup per arm. Arm B allocated 24 MiB of KV in `D3D12_Host`. Its decode phase hit Flash Attention six times per token and added one submission per attention layer. The prefill dispatch count was the same in both arms.

| Measured quantity                 |     CPU KV |   D3D12 KV |
| --------------------------------- | ---------: | ---------: |
| Decode tok/s                      |      59.83 |      56.23 |
| Prefill tok/s                     |     265.95 |     259.66 |
| Decode submissions                |     13,312 |     14,080 |
| Decode Flash Attention dispatches |          0 |        768 |
| Peak working set MiB              |        863 |        870 |
| Sampled DXGI usage / budget MiB   | 678 / 3801 | 678 / 3801 |

This pair confirms operator placement and a 6.0% decode regression under the measured setup. It supports keeping the path opt-in. The phase GPU timestamp aggregate increased by about 498 ms over 128 tokens. Kernel and submission changes should be measured separately before another throughput campaign.

The logit smoke fixed the token sequence with the shared short and standard prompts and physical microbatch one. It compared all 65,536 logits at each sampled position to the same hybrid-weight configuration with CPU KV. All columns were finite and top-1 agreed at all 36 positions. The minimum top-10 overlap was 8 out of 10. The JSON reports maximum absolute error and per-position NMSE as diagnostics. Full numerical qualification, cancellation, budget refusal, and UI/LAN gates remain under #754.
