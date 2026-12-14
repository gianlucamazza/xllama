- **Optional CPU MoE expert streaming for Linux builds.** With
  `XLLAMA_ENABLE_MOE_STREAMING=ON` (preset `linux-moe`) and the
  `patches/moe` patch applied, routed expert weights of supported MoE GGUFs
  stay on disk and pass through the bounded `MoeExpertCache` during
  `MUL_MAT_ID`. Default OFF; console builds are unchanged
  ([#480](https://github.com/gianlucamazza/xllama/issues/480)).
