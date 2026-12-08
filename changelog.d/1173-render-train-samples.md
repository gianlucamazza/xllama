- **`xllama-cli --render-train-samples` renders tool-calling training samples
  the way a tool proposal renders its request (#1173).** Each sample is one
  JSON object per line: OpenAI `messages` with `tool_calls` and tool results,
  plus `tools`, ending on the assistant turn to learn. It goes through the
  GGUF's own chat template, on the same path as `/v1/chat/completions` with
  tools, and is tokenized as a Session tokenizes a prompt. Each output line
  holds the request prompt, the target turn, the token ids and how many of
  them are the prompt's. A host trainer can then mask the prompt exactly and
  learn on the ids the console serves. A sample whose request is not a
  prefix of the whole render, or whose prompt tokens are not a prefix of its
  tokens, fails with its line number. `parse_tool_sample` (`tool_request.h`)
  and `render_tool_train_sample` (`tool_template.h`) are the library entry
  points.
