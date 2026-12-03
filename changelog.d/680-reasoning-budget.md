- **A reasoning budget caps how long a thinking model reasons before it answers.**
  `reasoning_budget_tokens` (llama-server's name; `thinking_budget_tokens` is
  its alias) on `/v1/chat/completions`, plain chat and tool proposals, streamed
  or not, and **Reasoning budget** in Settings for the GUI. When the reasoning
  reaches the budget, the decode loop closes the `<think>` block with one line
  and the model answers with the rest of `max_tokens`; the budget counts inside
  that limit and must be below it. `/v1/models` reports `reasoning_budget` per
  model (GGUF models that reason in `<think>` tags), and `/health` lists it.
  Host GSM8K evidence is in `bench/results/2026-12-02-reasoning-budget-gsm8k/`.
  Refs #680.
