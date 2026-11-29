#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""LAN API defaults for the host harnesses, read from the core headers.

The C++ headers own the values; this module only parses them, so a retune in
the header reaches every harness without a second literal to forget:

  DEFAULT_API_PORT   kDefaultApiPort           include/xllama/api_port.h
  RECOVERY_LIMIT_S   kClientGoneRecoveryLimit  include/xllama/sse.h
                     (kClientGoneRecoveryIntervals * kSseKeepaliveInterval)

API_PORT in the environment overrides the port, as validate-api.sh documents;
the harness that starts the endpoint writes it to LocalState\\api-port.txt.

Python: `import lan_api_defaults` from a script in scripts/.
Shell:  `source scripts/lan-api-defaults.sh`, which runs this file and reads
its KEY=value lines.
"""

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API_PORT_HEADER = ROOT / "include/xllama/api_port.h"
SSE_HEADER = ROOT / "include/xllama/sse.h"


def _read_int(path, pattern):
    match = re.search(pattern, path.read_text(encoding="utf-8"))
    if not match:
        raise RuntimeError(f"{path}: no match for {pattern!r}")
    return int(match.group(1))


def default_api_port(header=API_PORT_HEADER):
    return _read_int(header, r"kDefaultApiPort\s*=\s*(\d+)\s*;")


def recovery_limit_s(header=SSE_HEADER):
    intervals = _read_int(header, r"kClientGoneRecoveryIntervals\s*=\s*(\d+)\s*;")
    keepalive_ms = _read_int(header, r"kSseKeepaliveInterval\s*\{\s*(\d+)\s*\}")
    total_ms = intervals * keepalive_ms
    if total_ms % 1000:
        raise RuntimeError(f"recovery limit {total_ms} ms is not a whole second")
    return total_ms // 1000


DEFAULT_API_PORT = default_api_port()
RECOVERY_LIMIT_S = recovery_limit_s()


def api_port(environ=None):
    """API_PORT from the environment, else the header default."""
    value = (os.environ if environ is None else environ).get("API_PORT", "").strip()
    if not value:
        return DEFAULT_API_PORT
    if not value.isdigit() or not 0 < int(value) < 65536:
        raise ValueError(f"API_PORT={value!r} is not a TCP port")
    return int(value)


def api_origin(host=None, environ=None):
    """http://<host or XBOX_IP>:<api_port()>"""
    env = os.environ if environ is None else environ
    return f"http://{host or env['XBOX_IP']}:{api_port(env)}"


def main():
    print(f"XLLAMA_DEFAULT_API_PORT={DEFAULT_API_PORT}")
    print(f"XLLAMA_CLIENT_GONE_LIMIT_S={RECOVERY_LIMIT_S}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
