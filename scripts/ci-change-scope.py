#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Classify a pull request's changes for the CI fast path and per-job filters.

Docs-only mode (`--base`). Required checks cannot use a `paths:` filter (a skipped required check stays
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

Filter mode (`--filters FILE`, `-` for stdin). One workflow can run several
jobs that each start only when their own inputs change, as separate workflows
with `on.pull_request.paths` did. FILE holds `[name]` sections, one GitHub
path pattern per line (`*` stops at `/`, `**` does not; `#` starts a comment):

    [fence]
    include/xllama/*d3d12*
    tests/windows/d3d12-fence/**

It prints `name=true` or `name=false` for each section. Without `--base` (a
manual run) and on a git error every section is true; a malformed FILE exits
2, so the job fails instead of skipping. The workflow's own
`on.pull_request.paths` must be the union of its sections:
tests/test_ci_change_scope.py checks that for d3d12-warp.yml.
"""

import argparse
import fnmatch
import re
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


FILTER_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")


def pattern_regex(pattern: str):
    """A GitHub `paths` pattern as a regex. Only `*` and `**` are wildcards
    here; the other GitHub operators (`?`, `+`, `[]`, `!`) are refused."""
    if not pattern or any(c in pattern for c in "?+[]!"):
        raise ValueError(f"unsupported path pattern: {pattern!r}")
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def parse_filters(text: str) -> dict:
    """`[name]` sections of path patterns, in file order."""
    filters = {}
    current = None
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
            if not FILTER_NAME.fullmatch(current) or current in filters:
                raise ValueError(f"line {n}: bad or repeated filter name {current!r}")
            filters[current] = []
        elif current is None:
            raise ValueError(f"line {n}: pattern before the first [name]")
        else:
            pattern_regex(line)
            filters[current].append(line)
    if not filters or not all(filters.values()):
        raise ValueError("every [name] needs at least one pattern")
    return filters


def match_filters(filters: dict, paths) -> dict:
    paths = [p for p in paths if p]
    return {
        name: any(pattern_regex(pat).match(p) for pat in patterns for p in paths)
        for name, patterns in filters.items()
    }


def run_filters(source: str, base) -> int:
    try:
        text = sys.stdin.read() if source == "-" else open(source, encoding="utf-8").read()
        filters = parse_filters(text)
    except (OSError, ValueError) as exc:
        print(f"ci-change-scope: {exc}", file=sys.stderr)
        return 2
    if base is None:
        result = {name: True for name in filters}
    else:
        try:
            result = match_filters(filters, changed_paths(base))
        except (subprocess.CalledProcessError, OSError) as exc:
            print(f"ci-change-scope: {exc}; running every job", file=sys.stderr)
            result = {name: True for name in filters}
    for name, hit in result.items():
        print(f"{name}={'true' if hit else 'false'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", help="base commit of the pull request")
    ap.add_argument("--filters", metavar="FILE", help="per-job path filters ('-' reads stdin)")
    args = ap.parse_args(argv)
    if args.filters is not None:
        return run_filters(args.filters, args.base)
    if args.base is None:
        ap.error("--base is required without --filters")
    try:
        result = docs_only(changed_paths(args.base))
    except (subprocess.CalledProcessError, OSError) as exc:
        print(f"ci-change-scope: {exc}; running the full pipeline", file=sys.stderr)
        result = False
    print(f"docs_only={'true' if result else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
