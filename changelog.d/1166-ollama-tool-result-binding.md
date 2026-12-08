- **`/api/chat` accepts a tool result without `tool_name` (#1166).** Ollama's
  API makes `tool_name` optional, so a client that sent only `content`, or an
  OpenAI-style `tool_call_id`, got a 400 on its first tool result. A result now
  binds by `tool_name`, else by `tool_call_id`, else to the oldest open call,
  and is still rendered in the order the assistant made the calls. xllama is
  not affiliated with Ollama.
