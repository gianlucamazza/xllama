- **A stalled model download no longer waits forever.** When no headers or
  body bytes arrive for 60 s, the download cancels that try and retries; after
  three tries it fails with `Download stalled on <file>: no data for 60 s`. A
  slow download that keeps receiving data is not cut. A file whose SHA-256
  does not match the catalogue now uses the tries left before it fails,
  since a body corrupted in transit is as transient as a dropped connection.
  A file is complete once its pinned size has arrived, so a server that keeps
  the connection open after the last byte no longer turns a complete
  download into a stall.
  This covers the first-run model choice, the catalogue and `POST /api/pull`
  (#1192).
