- **Structured output on the LAN API.** `/v1/chat/completions` accepts
  `response_format` `{"type":"json_object"}` and `{"type":"json_schema",…}`,
  and the native Ollama routes accept `format` `"json"` or a schema object. A
  GGUF chat model's reply is held to a grammar that llama.cpp derives from the
  schema; reasoning is off for such a request. Tools with a JSON format, a
  model that always reasons, and ONNX models are refused with 400. `/health`
  lists the three response formats and `/v1/models` reports
  `capabilities.response_format` (#1169).
