- **The Store SKU lists only App-budget CPU chat models.**
  The signed catalogue stays one file; entries with `store: true` that are
  not image models, not ORT/DirectML, and do not request GPU offload remain.
  The default is `lfm25-350m` (LFM2.5-350M, Liquid AI), downloaded from
  Hugging Face after the Before you start notice. No model ships in the
  package. Image generation is hidden in this SKU. Developer Mode still sees
  the full catalogue.
  Refs #971.
