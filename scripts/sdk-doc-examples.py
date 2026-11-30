#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Write the docs/sdk/ usage examples out as C++ sources for the test build.

A fenced block opened with ```cpp example is a usage example: a reader copies
it, so it must compile and link against the `xllama` target as written. Blocks
opened with plain ```cpp are reference listings (declarations), which
check-coherence.py compares with the headers instead.

An example that defines `int main` is a whole program and becomes its own
source file, unchanged. Any other example is a run of statements: it becomes
the body of a function with external linkage, so the linker resolves every
xllama symbol it names. Each such source includes the common standard headers
and every public header, as a reader would include the ones the surrounding
text names. A run of statements may end with values it does not use yet: the
reader's own code continues from there.

Usage: sdk-doc-examples.py OUT_DIR
Prints one generated path per line; tests/CMakeLists.txt builds them.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STD_HEADERS = ("cstdio", "mutex", "string", "string_view", "vector")
FENCE = re.compile(r"^```cpp example[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)


def examples(md: Path) -> list[tuple[int, str]]:
    """(1-based line of the first code line, code) for each example in |md|."""
    text = md.read_text(encoding="utf-8")
    return [(text.count("\n", 0, m.start(1)) + 1, m.group(1)) for m in FENCE.finditer(text)]


def render(md: Path, index: int, line: int, body: str, headers: list[str]) -> tuple[str, str]:
    """(file name, C++ source) for one example."""
    stem = f"{md.stem}_{index}"
    origin = f"// Generated from docs/sdk/{md.name}, example {index}. Edit the Markdown.\n"
    # Compiler diagnostics name the Markdown file and line, not this source.
    here = f'#line {line} "docs/sdk/{md.name}"\n'
    if re.search(r"\bint\s+main\s*\(", body):
        return f"main_{stem}.cpp", origin + here + body
    includes = "".join(f"#include <{h}>\n" for h in STD_HEADERS)
    includes += "".join(f'#include "xllama/{h}"\n' for h in headers)
    indented = "".join(f"    {line}\n" if line.strip() else "\n" for line in body.splitlines())
    source = (
        f"{origin}{includes}\n"
        f"void xllama_doc_example_{stem}();\n"
        f"void xllama_doc_example_{stem}() {{\n{here}{indented}}}\n"
    )
    return f"fragment_{stem}.cpp", source


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    headers = sorted(p.name for p in (ROOT / "include/xllama").glob("*.h"))
    written: list[Path] = []
    for md in sorted((ROOT / "docs/sdk").glob("*.md")):
        for i, (line, body) in enumerate(examples(md)):
            name, source = render(md, i, line, body, headers)
            path = out / name
            # Rewrite only on change, so a reconfigure does not rebuild them all.
            if not path.exists() or path.read_text(encoding="utf-8") != source:
                path.write_text(source, encoding="utf-8")
            written.append(path)
    if not written:
        print("sdk-doc-examples.py: no ```cpp example block under docs/sdk/", file=sys.stderr)
        return 1
    for stale in set(out.glob("*.cpp")) - set(written):
        stale.unlink()
    print("\n".join(str(p) for p in written))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
