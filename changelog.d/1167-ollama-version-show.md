- **The LAN API serves `GET /api/version` and `POST /api/show` (#1167).** Some
  Ollama-mode clients probe them before a request, and their connection check
  failed with "no such endpoint". `/api/version` reports xllama's package
  version, never an Ollama version. `/api/show` reports a listed model's
  capabilities, its format, its architecture and trained context from the GGUF
  header, and its `num_ctx`; an unlisted id is 404. `/health` adds
  `ollama_show`. xllama is not affiliated with Ollama.
