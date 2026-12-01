#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Classify a pull request's changes for the CI fast path.

Required checks cannot use a `paths:` filter (a skipped required check stays
pending), so every required job still runs. For a pull request whose every
changed path is documentation or recorded evidence, the UWP package build and
the CodeQL analysis skip their one heavy step; `build (linux)` always runs in
full, so the documentation checks and the unit tests still gate the PR.

This file is the single home of that allow-list. It is an allow-list, not a
deny-list: any path it does not name — code, scripts, workflows, the catalogue,
CMake files, LICENSES/ (packaged into the MSIX) — means a full run.

The diff runs with --no-renames: git otherwise reports a rename under its new
path only, and a file moved from code into docs/ would pass as docs-only.

Usage (in a workflow step):
    python3 scripts/ci-change-scope.py --base "$BASE_SHA" >> "$GITHUB_OUTPUT"
prints `docs_only=true` or `docs_only=false`. Any error prints false.
"""

import argparse
import fnmatch
import subprocess
import sys

# Paths that no build, test or package consumes. build (linux) still checks
# them (prettier, check-coherence, generate-benchmark-summary --check,
# build-research-package --check, validate-benchmark).
DOCS_ONLY_PATTERNS = (
    "*.md",  # Markdown at the root (README, CHANGELOG, ROADMAP, AGENTS)
    "docs/*",
    "changelog.d/*",
    "bench/results/*",
    "paper/*",
)

# Markdown under these trees can be read by a build or a package, so it does
# not qualify even though it matches "*.md" elsewhere.
NEVER_DOCS_PREFIXES = ("uwp/", "llama.cpp/", "vendor/", "LICENSES/", ".github/")


def is_docs_only_path(path: str) -> bool:
    if not path or any(path.startswith(p) for p in NEVER_DOCS_PREFIXES):
        return False
    if "/" not in path:
        return fnmatch.fnmatch(path, "*.md")
    if path.endswith(".md") and not path.startswith(("docs/", "bench/results/", "paper/")):
        # Markdown beside code (training/README.md, scripts/…) stays docs-only:
        # nothing compiles or packages it.
        return True
    return any(fnmatch.fnmatch(path, pat) for pat in DOCS_ONLY_PATTERNS if "/" in pat)


def docs_only(paths) -> bool:
    paths = [p for p in paths if p]
    return bool(paths) and all(is_docs_only_path(p) for p in paths)


def changed_paths(base: str) -> list:
    out = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", f"{base}...HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout
    return out.splitlines()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="base commit of the pull request")
    args = ap.parse_args(argv)
    try:
        result = docs_only(changed_paths(args.base))
    except (subprocess.CalledProcessError, OSError) as exc:
        print(f"ci-change-scope: {exc}; running the full pipeline", file=sys.stderr)
        result = False
    print(f"docs_only={'true' if result else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
