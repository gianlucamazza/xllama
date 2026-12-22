- **The LAN API refuses a `Host` header that names an unknown DNS name.** A web
  page could repoint its own name at the console (DNS rebinding) and read the
  GET routes as same-origin. Addresses, names without a dot and `.local` names
  are served as before; any other name gets `403` until it is listed in
  `LocalState\api-hosts.txt`, for example a router name such as `xbox.lan`.
  An HTTP/1.1 request without `Host`, or with two, gets `400`
  ([#1273](https://github.com/gianlucamazza/xllama/issues/1273)).
