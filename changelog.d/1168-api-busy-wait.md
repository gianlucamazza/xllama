- **A LAN API request waits for a busy console instead of failing at once.**
  A request that finds another job running (another request, a chat turn on
  the console, image generation or training) waits up to 15 seconds for it,
  and up to three requests wait at a time. A `busy` 503 now carries a
  `Retry-After` header. Chat on the console still does not wait. (#1168)
