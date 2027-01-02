- **The ONNX GPU chat model works again after a dictation with Whisper small.**
  ONNX Runtime GenAI cannot keep two DirectML models loaded: closing the
  transcription model left `smollm2-360m-dml-fp16-v2` answering every turn with
  an error until it was loaded again. The app now releases the chat model first
  and loads it again at the next turn. Other chat models stay loaded as before.
  (#1340)
