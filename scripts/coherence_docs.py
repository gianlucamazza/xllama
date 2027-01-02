# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Markdown checks shared by the xllama coherence runner and fixture tests."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import bench_roofline

ROOT = Path(__file__).resolve().parents[1]


def tracked_files(root: Path, *patterns: str) -> list[str]:
    """Repo-relative paths git tracks under `root`, optionally by pathspec."""
    r = subprocess.run(
        ["git", "ls-files", *patterns], cwd=root, capture_output=True, text=True, check=False
    )
    return [rel for rel in r.stdout.splitlines() if rel]


def _markdown_files(root: Path) -> list[str]:
    """Only project-owned, tracked documents count, even in a dirty checkout."""
    return sorted(
        rel for rel in tracked_files(root, "*.md", "*.markdown")
        if not rel.startswith("vendor/")
    )


def _prose(md: Path) -> str:
    """Keep code examples such as C++ lambdas out of link validation."""
    text = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8"), flags=re.DOTALL)
    # A span closes on a backtick run as long as the one that opened it.
    return re.sub(r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\1(?!`)", "", text)


_MD_LINK = re.compile(r"\]\(([^)\s]+)\)")
_EXPLICIT_ANCHOR = re.compile(r"""<[a-z0-9]+\b[^>]*?\b(?:id|name)=["']([^"']+)["']""", re.I)


def _doc_anchors(text: str) -> set[str]:
    return bench_roofline.heading_anchors(text) | set(_EXPLICIT_ANCHOR.findall(text))


def check_doc_anchors(err, good, root: Path = ROOT, md_files=None) -> None:
    """A `file.md#section` or `#section` link names a heading that exists.

    The relative-link check stops at the file. A renamed heading left every
    link to it pointing at the top of the page, and nothing said so.
    """
    if md_files is None:
        md_files = _markdown_files(root)
    anchors: dict[Path, set[str]] = {}
    broken, checked = [], 0
    for rel in sorted(md_files):
        doc = root / rel
        text = _prose(doc)
        for link in _MD_LINK.findall(text):
            if link.startswith(("http", "mailto:")) or "#" not in link:
                continue
            target, frag = link.split("#", 1)
            dest = (doc.parent / target).resolve() if target else doc
            if dest.suffix not in (".md", ".markdown") or not dest.is_file() or not frag:
                continue
            if dest not in anchors:
                anchors[dest] = _doc_anchors(dest.read_text(encoding="utf-8"))
            checked += 1
            if frag not in anchors[dest]:
                broken.append(f"{rel}: {link}")
    for item in broken:
        err(f"link to a heading that does not exist: {item}")
    if not broken:
        good(f"heading anchors resolve across {checked} Markdown links")


def check_links(err, good, root: Path = ROOT):
    """Validate local targets and return the paths used for reachability."""
    def broken_links(md: Path) -> list[str]:
        broken: list[str] = []
        text = _prose(md)
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if link.startswith(("http", "#", "mailto:")):
                continue
            target = link.split("#")[0]
            if not target:
                continue
            p = md.parent / target
            if not p.exists() and not (root / target).exists():
                broken.append(link)
        return broken

    md_files = [root / rel for rel in _markdown_files(root)]
    if not md_files:
        err("no tracked Markdown files found — is this a git checkout?")
        return []
    link_errors = 0
    for path in md_files:
        broken = broken_links(path)
        if broken:
            err(f"{path.relative_to(root)} broken links: {broken[:8]}")
            link_errors += 1
    if not link_errors:
        good(f"relative links OK across {len(md_files)} Markdown files")
    return md_files


def check_docs_reachable(md_files, err, good, root: Path = ROOT):
    """Every doc is reachable from docs/README.md."""
    # docs/README.md is the index. A doc no link chain reaches from it is a fact
    # nobody finds (two plans and two evidence bundles were orphaned this way).
    # A link to a directory reaches its README.md, or, without one, every
    # Markdown file in it and each subdirectory's README.md.
    reach_exempt: tuple[str, ...] = ()  # generated/vendored trees only; none today
    root = root.resolve()
    tracked = {p.resolve() for p in md_files}
    docs_md = {
        p for p in tracked if p.is_relative_to(root / "docs")
    }

    def doc_targets(md: Path) -> list[Path]:
        out: list[Path] = []
        for link in _MD_LINK.findall(_prose(md)):
            if link.startswith(("http", "#", "mailto:")):
                continue
            tgt = (md.parent / link.split("#")[0]).resolve()
            if tgt.is_dir():
                readme = tgt / "README.md"
                if readme in tracked:
                    out.append(readme)
                else:
                    out += sorted(tgt.glob("*.md"))
                    out += sorted(tgt.glob("*.markdown"))
                    out += sorted(tgt.glob("*/README.md"))
            elif tgt.suffix in (".md", ".markdown"):
                out.append(tgt)
        return out

    reached: set[Path] = set()
    todo = [root / "docs/README.md"]
    while todo:
        cur = todo.pop()
        if cur in reached or cur not in tracked or not cur.is_file():
            continue
        reached.add(cur)
        todo += doc_targets(cur)
    orphans = sorted(
        str(p.relative_to(root))
        for p in docs_md - reached
        if not str(p.relative_to(root)).startswith(reach_exempt)
    )
    for o in orphans:
        err(f"{o} is not reachable from docs/README.md; add it to the index")
    if not orphans:
        good(f"every docs/ Markdown file is reachable from docs/README.md ({len(docs_md)})")


def check_docs_index(err, good, root: Path = ROOT):
    """Docs/README.md is an index: no perf figures, no release versions."""
    idx = (root / "docs/README.md").read_text(encoding="utf-8")
    idx_text = re.sub(r"\]\([^)]*\)", "]", idx)  # link targets name release files
    idx_text = re.sub(r"releases/v[\d.]+\.md", "", idx_text)
    idx_bad = re.findall(r"\d+(?:\.\d+)?\s*tok/s", idx_text)
    idx_bad += re.findall(
        r"\b\d+\.\d+\.\d+\.\d+\b|(?<![\w/.-])v\d+\.\d+(?:\.\d+)?\b", idx_text
    )
    for hit in idx_bad:
        err(f"docs/README.md carries {hit!r}; link the owning doc instead")
    if not idx_bad:
        good("docs/README.md holds no tok/s figure or release version")
