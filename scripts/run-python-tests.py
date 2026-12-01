#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Run the Python test modules of one or more groups.

tests/python-tests.txt is the one list of Python test modules: one module per
line, sorted, followed by the groups it runs in. A group is one CI step. The
workflows and a developer run the same command, so adding a module is one new
line in that file and nothing else (#1023).

Usage:
  scripts/run-python-tests.py GROUP [GROUP ...]   run the groups' modules
  scripts/run-python-tests.py --list GROUP [...]  print them, one per line
  scripts/run-python-tests.py --groups            print the group names
  scripts/run-python-tests.py --stdlib            run every group that needs only
                                                  the standard library
  scripts/run-python-tests.py --all               run every group

--stdlib and --all run one process per group and report the groups that fail.
A group that needs packages beyond the standard library has a line
`@requires <group> <package> ...` in tests/python-tests.txt; versions are
pinned in .github/tool-versions.conf. Exit status: 0 pass, 1 a test failed,
2 usage or a malformed group file."""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUP_FILE = ROOT / "tests" / "python-tests.txt"
MODULE = re.compile(r"tests/test_\w+\.py")
GROUP = re.compile(r"[a-z0-9][a-z0-9-]*")


def load_groups(path: Path = GROUP_FILE) -> dict[str, list[str]]:
    """{group: [module, ...]} with modules in file order. Raises ValueError on a
    line that is not `tests/test_<name>.py group [group ...]`, a module listed
    twice, or lines out of order."""
    groups: dict[str, list[str]] = {}
    seen: list[str] = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("@"):
            continue
        module, *names = line.split()
        where = f"{path.name} line {number}"
        if not MODULE.fullmatch(module):
            raise ValueError(f"{where}: expected tests/test_<name>.py, got {module!r}")
        if not names:
            raise ValueError(f"{where}: {module} has no group")
        for name in names:
            if not GROUP.fullmatch(name):
                raise ValueError(f"{where}: bad group name {name!r}")
        if module in seen:
            raise ValueError(f"{where}: {module} is listed twice; put its groups on one line")
        if seen and module < seen[-1]:
            raise ValueError(f"{where}: {module} is out of order; keep the lines sorted")
        seen.append(module)
        for name in names:
            groups.setdefault(name, []).append(module)
    return groups


def load_requirements(path: Path = GROUP_FILE) -> dict[str, list[str]]:
    """{group: [package, ...]} from the `@requires <group> <package> ...` lines."""
    requires: dict[str, list[str]] = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line.startswith("@"):
            continue
        directive, *rest = line.split()
        if directive != "@requires" or len(rest) < 2:
            raise ValueError(
                f"{path.name} line {number}: expected `@requires <group> <package> ...`")
        requires[rest[0]] = rest[1:]
    return requires


def modules_of(groups: dict[str, list[str]], names: list[str]) -> list[str]:
    unknown = [n for n in names if n not in groups]
    if unknown:
        raise KeyError(
            f"unknown group(s): {', '.join(unknown)}; groups are: {', '.join(sorted(groups))}"
        )
    modules: list[str] = []
    for name in names:
        modules += [m for m in groups[name] if m not in modules]
    return modules


def run(modules: list[str]) -> int:
    return subprocess.run([sys.executable, "-m", "unittest", *modules], cwd=ROOT).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("group", nargs="*")
    parser.add_argument("--list", action="store_true", help="print the modules instead of running")
    parser.add_argument("--groups", action="store_true", help="print the group names")
    parser.add_argument("--stdlib", action="store_true",
                        help="run every group that needs only the standard library")
    parser.add_argument("--all", action="store_true", help="run every group")
    args = parser.parse_args()
    try:
        groups = load_groups()
        requires = load_requirements()
        unknown = sorted(set(requires) - set(groups))
        if unknown:
            raise ValueError(f"@requires names unknown group(s): {', '.join(unknown)}")
    except (OSError, ValueError) as exc:
        print(f"run-python-tests: {exc}", file=sys.stderr)
        return 2
    if args.groups:
        print("\n".join(sorted(groups)))
        return 0
    if args.all or args.stdlib:
        chosen = [n for n in sorted(groups) if args.all or n not in requires]
        failed = [name for name in chosen if run(groups[name]) != 0]
        if failed:
            print(f"run-python-tests: failed groups: {', '.join(failed)}", file=sys.stderr)
        return 1 if failed else 0
    if not args.group:
        print(
            f"run-python-tests: name a group ({', '.join(sorted(groups))}), --stdlib or --all",
            file=sys.stderr,
        )
        return 2
    try:
        modules = modules_of(groups, args.group)
    except KeyError as exc:
        print(f"run-python-tests: {exc.args[0]}", file=sys.stderr)
        return 2
    if args.list:
        print("\n".join(modules))
        return 0
    return 1 if run(modules) != 0 else 0


if __name__ == "__main__":
    sys.exit(main())
