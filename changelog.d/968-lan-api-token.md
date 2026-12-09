- **An optional token for the LAN API.** With a token in
  `LocalState\api-token.txt`, every route except discovery (`/health`,
  `/v1/models`, `/api/tags`, `/api/version`) needs
  `Authorization: Bearer <token>`, the header OpenAI-compatible clients send
  for an API key, and answers 401 without it. A file without a valid token
  refuses those routes rather than leaving the API open. Without the file
  nothing changes. `/health` reports `token_required` (#968).
