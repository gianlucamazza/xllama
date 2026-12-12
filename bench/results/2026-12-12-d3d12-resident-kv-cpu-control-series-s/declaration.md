## Direct Series S CPU-KV comparison preregistration

Use the signed 1.13.0.3979 candidate from #1247, LFM2.5-1.2B Instruct QAD-Q4_0, SHA-256 `bb741ebb106d543e9de114b843a3d3d73d51c74b5801e69da2abde821a0cb3e1`, context 2048, F16 KV and the short and long prompt files pinned in #1243. Keep the LFM2 order knob and the qualified GPU operators on in both arms. Vary only the resident KV option: A uses CPU KV and B uses the combined Flash, Q8_0 and projection path. Require resident placement and Flash GPU dispatch only in B. Dispatch profiling is off.

Each surface uses 20 matched pairs with alternating AB and BA and a fresh process for each arm. The short and long prompts run in that order. Both arms use a 128-token cap and temperature zero. Retain all attempts. Each measured cell requires 20 pairs with equal positive prefill counts and 128 generated tokens. Report client-observed LAN latency separately from the engine TTFT.

Use the #313 paired nonparametric percentile bootstrap with 10,000 resamples and seed 20261107. Non-regression requires a decode throughput lower 95% bound of at least 0.97, an engine TTFT upper bound at most 1.05, and a process working-set peak increase upper bound at most 32 MiB. Prefill is reported. This declaration applies to Series S and keeps the separate Series X receipt open.
