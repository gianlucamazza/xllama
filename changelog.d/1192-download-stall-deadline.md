- **A stalled model download is retried instead of waiting forever.** A
  connection that sends no response or no body data for 60 seconds is
  cancelled and counts as a failed try, so the downloader's three tries now
  cover a quiet Wi-Fi or CDN link. A file whose SHA-256 does not match its pin
  is fetched again too, instead of failing at once. This applies to Choose a
  model, Settings and `POST /api/pull` (#1192).
