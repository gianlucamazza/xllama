#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Unreleased changelog entries live in changelog.d/, one file per change.

Every pull request used to add its line at the same place under
`## [Unreleased]` in CHANGELOG.md, so two open pull requests conflicted there
and a conflicting pull request gets no CI. A fragment is its own file, so two
changes never touch the same lines.

  python3 scripts/changelog.py --check          the rules below hold
  python3 scripts/changelog.py --unreleased     print the next release's entries
  python3 scripts/changelog.py --release 1.13.0 [--notes docs/releases/v1.13.0.md]
                                                 move the fragments into CHANGELOG.md

Rules:
- changelog.d/ holds README.md and fragments named <anything>.md.
- A fragment is one or more Keep a Changelog list entries: every block starts
  with "- ". No headings, no prose outside an entry.
- `## [Unreleased]` in CHANGELOG.md holds UNRELEASED_NOTE and no entry.
- A release takes the fragments in file-name order.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRAGMENTS = "changelog.d"
UNRELEASED_HEADING = "## [Unreleased]"
UNRELEASED_NOTE = ("Entries for the next release are in [`changelog.d/`](changelog.d/README.md), "
                   "one file per change.")


def fragment_paths(root):
    directory = root / FRAGMENTS
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.name != "README.md")


def fragment_errors(path):
    name = f"{FRAGMENTS}/{path.name}"
    if path.suffix != ".md":
        return [f"{name}: a fragment is a .md file"]
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return [f"{name}: empty fragment"]
    # Blank-line separated blocks; each must open a list entry. A wrapped or
    # indented continuation line belongs to the entry above it.
    for block in re.split(r"\n\s*\n", text.strip("\n")):
        first = block.splitlines()[0]
        if not first.startswith("- "):
            return [f"{name}: every block must be a list entry starting with '- ' "
                    f"(found {first[:40]!r})"]
    return []


def unreleased_section(text):
    """The body of `## [Unreleased]`, or None when the heading is missing."""
    match = re.search(r"^## \[Unreleased\]\n(.*?)(?=^## \[|\Z)", text, re.S | re.M)
    return None if match is None else match.group(1)


def check(root=ROOT):
    errors = []
    body = unreleased_section((root / "CHANGELOG.md").read_text(encoding="utf-8"))
    if body is None:
        errors.append("CHANGELOG.md: no `## [Unreleased]` section")
    else:
        direct = [line for line in body.splitlines() if line.startswith("- ")]
        if direct:
            errors.append(
                f"CHANGELOG.md: {len(direct)} entr{'y' if len(direct) == 1 else 'ies'} written "
                f"under [Unreleased] ({direct[0][:60]!r}…). Put each change in its own file "
                f"under {FRAGMENTS}/ instead (see {FRAGMENTS}/README.md); a shared list "
                "conflicts between open pull requests.")
        elif body.strip() != UNRELEASED_NOTE:
            errors.append("CHANGELOG.md: [Unreleased] must hold only the pointer to "
                          f"{FRAGMENTS}/ (scripts/changelog.py UNRELEASED_NOTE)")
    for path in fragment_paths(root):
        errors.extend(fragment_errors(path))
    return errors


def unreleased(root=ROOT):
    return "".join(p.read_text(encoding="utf-8").strip("\n") + "\n" for p in fragment_paths(root))


def release(root, version, notes=None):
    errors = check(root)
    if errors:
        sys.exit("\n".join(errors))
    paths = fragment_paths(root)
    if not paths:
        sys.exit(f"no fragment in {FRAGMENTS}/: nothing to release")
    changelog = root / "CHANGELOG.md"
    text = changelog.read_text(encoding="utf-8")
    if re.search(rf"^## \[{re.escape(version)}\]", text, re.M):
        sys.exit(f"CHANGELOG.md already has a [{version}] section")
    section = f"## [{version}]\n\n"
    if notes:
        section += f"User-facing notes: [{notes}]({notes}).\n\n"
    section += unreleased(root) + "\n"
    marker = f"{UNRELEASED_HEADING}\n\n{UNRELEASED_NOTE}\n\n"
    if marker not in text:
        sys.exit("CHANGELOG.md: cannot find the [Unreleased] section to insert after")
    changelog.write_text(text.replace(marker, marker + section, 1), encoding="utf-8")
    for path in paths:
        path.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--unreleased", action="store_true")
    mode.add_argument("--release", metavar="VERSION")
    parser.add_argument("--notes", help="path of the user-facing release notes to link")
    args = parser.parse_args(argv)
    if args.check:
        errors = check()
        for error in errors:
            print(error, file=sys.stderr)
        return 1 if errors else 0
    if args.unreleased:
        sys.stdout.write(unreleased())
        return 0
    release(ROOT, args.release, args.notes)
    print(f"moved the fragments into CHANGELOG.md [{args.release}]; run prettier on it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
