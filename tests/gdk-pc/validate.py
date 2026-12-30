# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Run the Windows GDK smoke in fresh processes. Default requires Gaming Services."""
import argparse
import hashlib
from pathlib import Path
import platform
import re
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--wine", action="store_true")
    args = parser.parse_args()
    exe = args.exe.resolve(strict=True)
    model = args.model.resolve(strict=True)
    if args.wine and not args.core_only:
        parser.error("Wine is only used for the core-only check")
    command = (["wine"] if args.wine else []) + [str(exe)]
    with model.open("rb") as stream:
        print(platform.platform(), model.name, hashlib.file_digest(stream, "sha256").hexdigest())

    def check(arguments, code, pattern):
        run = subprocess.run(command + arguments, cwd=exe.parent, capture_output=True,
                             encoding="utf-8", errors="replace", timeout=120)
        output = run.stdout + run.stderr
        if run.returncode != code or not re.search(pattern, output):
            raise SystemExit(f"{arguments} returned {run.returncode}, expected {code}\n{output}")
        print("PASS", arguments, "exit", code)

    check([], 2, "Usage:")
    with tempfile.TemporaryDirectory() as tmp:
        missing = str(Path(tmp) / "missing.gguf")
        path = str(model)
        if args.wine:
            path, missing = ["Z:" + p.replace("/", "\\") for p in (path, missing)]
        for flags in ([["--core-only"]] if args.core_only else [["--core-only"], []]):
            check(flags + [missing], 1, "Session creation failed:")
            for _ in range(2):
                check(flags + [path], 0, r"GGUF CPU smoke passed \([1-9]\d* tokens\)")


if __name__ == "__main__":
    main()
