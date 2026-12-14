#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
r"""Fail when a tracked file holds a private LAN address or a user-home path.

Receipts and logs are committed as they were measured, so a console's LAN address
or the author's home directory can slip into the tree. This check keeps them out
(forward only; history is not rewritten).

It reports, per tracked text file and line:
  * RFC 1918 addresses: 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16;
  * home-directory paths: /home/<user>/, /Users/<user>/ and C:\Users\<user>\
    (also with JSON-escaped backslashes or forward slashes).

Replace a hit with a placeholder: <console-ip>, <lan-host>, <home>, <tmp>.

Not reported:
  * the RFC 5737 documentation ranges (192.0.2.0/24, 198.51.100.0/24,
    203.0.113.0/24), which are not private addresses; use them in examples;
  * the files in ALLOWED_FILES below, each with its reason.

The report names the file, the line and the kind of hit, not the matched text,
so a CI log does not repeat it.

Usage: scripts/check-private-details.py [--root DIR]
Exit status: 0 clean, 1 hits found, 2 usage or git error.
"""

from __future__ import annotations

import argparse
import ipaddress
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Whole files that may hold such strings, and why. Keep this list short: a new
# receipt or log gets a placeholder, not an entry here.
ALLOWED_FILES: dict[str, str] = {
    "scripts/check-private-details.py": "this check: its docstring and patterns",
    "tests/test_check_private_details.py": "this check's unit test: synthetic samples",
    "tests/test_api_origin.cpp": "test fixture: origin allowlist samples",
    "tests/test_lan_api_defaults.py": "test fixture: sample addresses",
    "docs/audit/excellence/execution-2026-11-07/peft-candidate/candidate-report.json":
        "third-party package documentation captured verbatim (sample output, not ours)",
    "docs/audit/excellence/execution-2026-11-07/peft-candidate2/report.json":
        "third-party package documentation captured verbatim (sample output, not ours)",
}

# A home path whose user is one of these is an example, not a person: sample
# model output and test paths use them. Case-insensitive.
PLACEHOLDER_USERS = frozenset(
    {"user", "username", "usuario", "utente", "someone", "someuser", "you", "example"}
)

# RFC 5737 documentation ranges. They are not RFC 1918, so they never match; the
# explicit list keeps that decision visible and tested.
DOCUMENTATION_NETWORKS = tuple(
    ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")
)
PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)

_IPV4 = re.compile(r"(?<![\w.])(\d{1,3}(?:\.\d{1,3}){3})(?![\w]|\.\d)")
_NAME = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
_HOME = re.compile(
    rf"(?<![\w.<])/(?:home|Users)/(?P<posix>{_NAME})/"
    rf"|(?<![\w])[Cc]:(?:\\+|/)Users(?:\\+|/)(?P<win>{_NAME})(?:\\+|/)"
)


def find_hits(text: str) -> list[tuple[int, str]]:
    """[(line number, kind)] for one file's text; kind is 'private-address' or
    'home-path'. A line with several hits reports each kind once."""
    hits: list[tuple[int, str]] = []
    for number, line in enumerate(text.splitlines(), 1):
        kinds: set[str] = set()
        for match in _IPV4.finditer(line):
            try:
                address = ipaddress.ip_address(match.group(1))
            except ValueError:
                continue  # an octet above 255: a version string, not an address
            if any(address in net for net in DOCUMENTATION_NETWORKS):
                continue
            if any(address in net for net in PRIVATE_NETWORKS):
                kinds.add("private-address")
        for match in _HOME.finditer(line):
            user = match.group("posix") or match.group("win")
            if user.lower() not in PLACEHOLDER_USERS:
                kinds.add("home-path")
        hits.extend((number, kind) for kind in sorted(kinds))
    return hits


def tracked_files(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"], check=True, capture_output=True
    ).stdout
    return [p for p in out.decode("utf-8", "surrogateescape").split("\0") if p]


def check(root: Path, allowed: dict[str, str] | None = None) -> list[tuple[str, int, str]]:
    allowed = ALLOWED_FILES if allowed is None else allowed
    found: list[tuple[str, int, str]] = []
    for rel in tracked_files(root):
        path = root / rel
        if rel in allowed or path.is_symlink() or not path.is_file():
            continue  # submodules (directories) and links hold no text of ours
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue  # binary
        for number, kind in find_hits(data.decode("utf-8", "replace")):
            found.append((rel, number, kind))
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root (default: this one)")
    args = parser.parse_args(argv)
    try:
        found = check(args.root)
    except (subprocess.CalledProcessError, OSError) as exc:
        print(f"error: cannot list tracked files: {exc}", file=sys.stderr)
        return 2
    for rel, number, kind in found:
        print(f"{rel}:{number}: {kind}")
    if found:
        files = len({rel for rel, _, _ in found})
        print(
            f"::error::{len(found)} private detail(s) in {files} file(s). Use a placeholder "
            "(<console-ip>, <lan-host>, <home>, <tmp>) or an RFC 5737 documentation address.",
            file=sys.stderr,
        )
        return 1
    print("ok: no private LAN address or home-directory path in tracked files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
