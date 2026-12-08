#!/usr/bin/env python3
"""Cross-check product SSOT: code, catalogue, pins, docs, generated benchmarks.

Exit 0 if coherent; non-zero with a report on failure. Safe to run without a
console. Requires nothing beyond the repo tree; optional xllama-cli validates
training jobs when present under build/.

Usage (from repo root):
  python3 scripts/check-coherence.py
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_roofline  # noqa: E402


def mainpage_sources() -> str:
    """MainPageController is split across uwp/MainPage.cpp and uwp/mainpage-*.cpp
    (#549); checks that look for code in it read all of them, so moving a
    function between those files cannot make a check pass or fail by accident."""
    uwp = ROOT / "uwp"
    files = [uwp / "MainPage.cpp", *sorted(uwp.glob("mainpage-*.cpp"))]
    return "\n".join(p.read_text(encoding="utf-8") for p in files)


WITHDRAWN_REPLAY_MARKER = "withdrawn-model-replay:"


def check_withdrawn_ids_not_live(withdrawn: set[str], err, good) -> None:
    """A withdrawn catalogue id may appear in code only to replay recorded
    evidence. Such a file carries the withdrawn-model-replay: marker with the
    receipt it replays; any other script or source naming the id fails.
    tests/ (which prove the withdrawal), bench/ and docs/ are records."""
    if not withdrawn:
        return
    pattern = re.compile(
        r"(?<![\w.-])(" + "|".join(re.escape(w) for w in sorted(withdrawn)) + r")(?![\w.])"
    )
    owner = ROOT / "include/xllama/withdrawn_models.h"
    exts = {".sh", ".py", ".cpp", ".h", ".c", ".ps1", ".json", ".xaml"}
    replay: list[str] = []
    bad = 0
    for top in ("scripts", "src", "include", "uwp"):
        for path in sorted((ROOT / top).rglob("*")):
            if not path.is_file() or path.suffix not in exts or path == owner:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if not pattern.search(text):
                continue
            rel = str(path.relative_to(ROOT))
            if WITHDRAWN_REPLAY_MARKER in text:
                replay.append(rel)
                continue
            line = text.count("\n", 0, pattern.search(text).start()) + 1
            err(
                f"{rel}:{line} names a withdrawn model id; drop it or mark the "
                f"file '{WITHDRAWN_REPLAY_MARKER} <receipt it replays>'"
            )
            bad += 1
    if not bad:
        good(f"withdrawn ids only in marked replay files: {', '.join(replay) or 'none'}")


def check_manifest_comments_carry_no_figures(cat: dict, err, good) -> None:
    """Measured figures ship from bench/results through docs/benchmarks.md; a
    catalogue _comment that copies a tok/s number goes stale silently."""
    figure = re.compile(
        r"\d+(?:\.\d+)?\s*(?:tok/s|MB peak)|\d+\.\d+\s*(?:prefill|decode)\b", re.I
    )
    stale = [n for n, e in cat.items() if figure.search(e.get("_comment", ""))]
    if stale:
        err(
            "manifest _comment carries a measured figure (link docs/benchmarks.md "
            "instead): " + ", ".join(sorted(stale))
        )
    else:
        good("manifest _comment fields carry no tok/s or peak figures")


def benchmark_rows_with_hosts(root: Path = ROOT) -> list[dict]:
    """The generated benchmark rows, each with the set of `host` values of the
    CSV rows its selector matches."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "generate_benchmark_summary", root / "scripts/generate-benchmark-summary.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    policy = json.loads((root / "bench/benchmark-summary.json").read_text(encoding="utf-8"))
    rows = gen.resolve_rows(policy)
    for row in rows:
        row["hosts"] = {
            r.get("host", "")
            for r in gen.load_csv(row["source"])
            if all(r.get(k) == v for k, v in row["selector"].items())
        }
    return rows


def check_catalogue_measurements(cat: dict, rows: list[dict], err, good) -> None:
    """A catalogue `measured` block is a copy of one generated benchmark row
    (bench/benchmark-summary.json) and the app shows it before a download as
    a Series S figure. It must equal that row, and the row must come from a
    Series S host. `recommended` marks one chat entry the Store SKU can list,
    so the first-launch choice has the same recommendation on every SKU."""
    measured = 0
    for name, entry in sorted(cat.items()):
        m = entry.get("measured")
        if m is None:
            continue
        measured += 1
        source = m.get("source", "")
        if not source.startswith("bench/results/"):
            err(f"{name}: measured.source must be a bench/results path, got {source!r}")
            continue
        matches = [
            r
            for r in rows
            if r["selector"].get("model") == name
            and r["source"] == source.removeprefix("bench/results/")
        ]
        if len(matches) != 1:
            err(
                f"{name}: measured.source {source} is not one row of "
                "bench/benchmark-summary.json for this model"
            )
            continue
        row = matches[0]
        want = {"decode_tps": round(row["decode"], 1), "peak_mib": int(row["ram"])}
        if row["prefill"] is not None:
            want["prefill_tps"] = round(row["prefill"], 1)
        got = {k: m.get(k) for k in want}
        if got != want or set(m) - {"decode_tps", "prefill_tps", "peak_mib", "source"}:
            err(f"{name}: measured {got} differs from its benchmark row {want}")
        if not all(h.startswith("xbox-series-s") for h in row.get("hosts", ())) or not row.get(
            "hosts"
        ):
            err(f"{name}: measured row {source} is not a Series S measurement")
    recommended = sorted(n for n, e in cat.items() if e.get("recommended"))
    if len(recommended) != 1:
        err(f"catalogue must recommend exactly one chat model, found {recommended}")
        return
    rec = cat[recommended[0]]
    problems = []
    if rec.get("role", "") in ("embedding", "transcription", "rerank") or rec.get("kind") == "diffusion":
        problems.append("not a chat model")
    if "measured" not in rec:
        problems.append("no measured figures")
    if not rec.get("store") or rec.get("kind", "ort-genai") == "ort-genai" or rec.get("gpu_layers", 0):
        problems.append("not on the Store allowlist")
    if problems:
        err(f"recommended model {recommended[0]}: " + ", ".join(problems))
    else:
        good(
            f"catalogue: {measured} measured entries match their benchmark rows; "
            f"recommended {recommended[0]}"
        )


def check_no_models_in_package(err, good, root: Path = ROOT) -> None:
    """No model ships in the MSIX (Developer Mode or Store): the project items
    may package the catalogue, never a weight file or a model directory."""
    text = (root / "uwp/xllama.vcxproj").read_text(encoding="utf-8")
    bad = []
    for include in re.findall(r'<(?:None|Content)\s+Include="([^"]+)"', text):
        path = include.replace("\\", "/").casefold()
        if re.search(r"\.(gguf|onnx|onnx\.data|safetensors|pt|pth|ckpt)$", path) or (
            path.startswith("models/") and path != "models/manifest.json"
        ):
            bad.append(include)
    if bad:
        err("uwp/xllama.vcxproj packages model files (models download on demand): " + ", ".join(bad))
    else:
        good("uwp/xllama.vcxproj packages no model files")


def check_wdp_base_url(err, good) -> None:
    """The Device Portal base URL has one home, wdp_base_url() and WDP_PORT in
    scripts/wdp-curl-auth.sh. A console script that builds the URL itself
    ignores WDP_PORT, so no other script may carry the portal port."""
    helper = ROOT / "scripts/wdp-curl-auth.sh"
    m = re.search(
        r'^WDP_PORT="\$\{WDP_PORT:-(\d+)\}"$',
        helper.read_text(encoding="utf-8"),
        re.M,
    )
    if not m:
        err("scripts/wdp-curl-auth.sh no longer defaults WDP_PORT")
        return
    port = m.group(1)
    literal = re.compile(rf"(?::|port\s*=\s*['\"]?){port}\b")
    bad = 0
    files = sorted(
        [*(ROOT / "scripts").glob("*.sh"), *(ROOT / "scripts").glob("*.py")]
    )
    for path in files:
        if path == helper:
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if literal.search(line):
                err(
                    f"{path.relative_to(ROOT)}:{i} builds the Device Portal URL "
                    "itself; use wdp_base_url / WDP_PORT from wdp-curl-auth.sh"
                )
                bad += 1
    if not bad:
        good(f"Device Portal URL: port {port} only in wdp-curl-auth.sh")


def check_changelog_fragments(err, good, root: Path = ROOT) -> None:
    """Unreleased entries live in changelog.d/, one file per change.

    A line added under `## [Unreleased]` is where two open pull requests
    conflicted, and a conflicting pull request gets no CI. The rules and the
    message are scripts/changelog.py's.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("xllama_changelog", ROOT / "scripts/changelog.py")
    changelog = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(changelog)
    errors = changelog.check(root)
    for message in errors:
        err(message)
    if not errors:
        good(f"changelog: [Unreleased] holds no entry; {len(changelog.fragment_paths(root))} "
             "fragment(s) in changelog.d/ are list entries")


def check_test_temp_paths(err, good, root: Path = ROOT) -> None:
    """A host test writes only inside a TestTmpDir (tests/test_tmpdir.h, #814).
    Several worktrees run ctest on one machine, so a name a test builds itself
    under the system temporary directory is shared between runs."""
    own_path = re.compile(r'temp_directory_path|"/tmp\b|\b(?:tmpnam|mkdtemp|mkstemp)\b')
    bad = 0
    tests = root / "tests"
    for path in sorted([*tests.glob("*.cpp"), *tests.glob("*.h")]):
        if path.stem == "test_tmpdir":
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if own_path.search(line):
                err(
                    f"{path.relative_to(root)}:{i} builds its own temporary "
                    "path; use TestTmpDir from tests/test_tmpdir.h"
                )
                bad += 1
    if not bad:
        good("host tests: temporary paths only through tests/test_tmpdir.h")


def check_shader_headers(err, good) -> None:
    """shaders/generated/*_dxil.h against shaders/targets.json and the HLSL
    sources: scripts/compile-shaders.py --check, which needs no dxc."""
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/compile-shaders.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode:
        for line in r.stderr.strip().splitlines() or [f"exit {r.returncode}"]:
            err(line)
    else:
        good(r.stdout.strip())


def check_tool_pins(err, good) -> None:
    """Tool and dependency pins have one home: .github/tool-versions.conf, with
    the interpreter in .python-version. Workflows must read them instead of
    carrying a literal, and every version AGENTS.md, CONTRIBUTING.md or docs/
    state must equal the pin."""
    env_path = ROOT / ".github/tool-versions.conf"
    pins: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"([A-Z_]+)=(\S+)$", line)
        if m:
            pins[m.group(1)] = m.group(2)
    required = (
        "CLANG_FORMAT_VERSION",
        "PRETTIER_VERSION",
        "SHELLCHECK_VERSION",
        "NUMPY_VERSION",
        "PYYAML_VERSION",
        "OPENAI_PYTHON_VERSION",
        "OPENAI_NODE_VERSION",
        "DXC_VERSION",
        "MATPLOTLIB_VERSION",
    )
    missing = [k for k in required if k not in pins]
    if missing:
        err(f".github/tool-versions.conf missing {missing}")
        return
    python_pin = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    bad = 0

    # Workflows: no literal pin, Python from .python-version.
    literal = re.compile(
        r"clang-format==\d|prettier@\d|SC_VER=v\d|numpy==\d|pyyaml==\d|matplotlib==\d"
        r"|openai[=@]=?\d|python-version:\s*['\"]?\d"
    )
    loads_env = 0
    for wf in sorted((ROOT / ".github/workflows").glob("*.yml")):
        text = wf.read_text(encoding="utf-8")
        for i, line in enumerate(text.splitlines(), 1):
            if literal.search(line):
                err(
                    f"{wf.relative_to(ROOT)}:{i} pins a version inline; read "
                    ".github/tool-versions.conf or .python-version"
                )
                bad += 1
        if "tool-versions.conf" in text:
            loads_env += 1
    linux = (ROOT / ".github/workflows/build-linux.yml").read_text(encoding="utf-8")
    for key in ("CLANG_FORMAT_VERSION", "PRETTIER_VERSION", "SHELLCHECK_VERSION"):
        if f"${key}" not in linux:
            err(f"build-linux.yml does not install from ${key}")
            bad += 1

    # Prose: every stated version must equal the pin.
    stated = {
        "CLANG_FORMAT_VERSION": re.compile(r"clang-format(?:==|@|\s+\**)(\d+\.\d+\.\d+)"),
        "PRETTIER_VERSION": re.compile(r"prettier(?:@|\s+\**)(\d+\.\d+\.\d+)"),
        "SHELLCHECK_VERSION": re.compile(
            r"(?i)shellcheck[^\n]*?\b(v\d+\.\d+\.\d+)"
        ),
        "OPENAI_PYTHON_VERSION": re.compile(r"\bopenai==(\d+\.\d+\.\d+)"),
        "OPENAI_NODE_VERSION": re.compile(r"\bopenai@(\d+\.\d+\.\d+)"),
        "DXC_VERSION": re.compile(r"\bdxc v?(\d+\.\d+\.\d+)"),
    }
    must_state = {
        "AGENTS.md": ("CLANG_FORMAT_VERSION", "PRETTIER_VERSION", "SHELLCHECK_VERSION"),
        "CONTRIBUTING.md": ("CLANG_FORMAT_VERSION", "PRETTIER_VERSION"),
        "docs/api-endpoint.md": ("OPENAI_PYTHON_VERSION", "OPENAI_NODE_VERSION"),
        "docs/architecture.md": ("DXC_VERSION",),
    }
    docs = ["AGENTS.md", "CONTRIBUTING.md", "README.md"] + sorted(
        str(p.relative_to(ROOT)) for p in (ROOT / "docs").rglob("*.md")
    )
    for rel in docs:
        text = (ROOT / rel).read_text(encoding="utf-8")
        for key, rx in stated.items():
            found = rx.findall(text)
            for v in found:
                if v != pins[key]:
                    err(f"{rel} states {key} {v}; .github/tool-versions.conf pins {pins[key]}")
                    bad += 1
            if key in must_state.get(rel, ()) and not found:
                err(f"{rel} no longer states {key} ({pins[key]})")
                bad += 1
    if "python-version-file: .python-version" not in linux:
        err("build-linux.yml must read Python from .python-version")
        bad += 1
    if not re.fullmatch(r"\d+\.\d+", python_pin):
        err(f".python-version is not MAJOR.MINOR: {python_pin!r}")
        bad += 1
    if not bad:
        good(
            f"tool pins: {len(pins)} in .github/tool-versions.conf, Python "
            f"{python_pin}; {loads_env} workflows read them, docs agree"
        )


LOG_GREP = re.compile(
    r"""grep\s+(?P<flags>-[A-Za-z]+)\s+(?:--\s+)?'(?P<pattern>[^']+)'\s+"\$\{?\w*[Ll][Oo][Gg]\w*\}?\"""")
LOG_GREP_RUNTIME = "log-grep: runtime"


def log_grep_literals(flags: str, pattern: str) -> list[str]:
    """The literal runs of a grep pattern that the C++ sources must contain.

    A basic pattern alternates with \\| and an extended one with |; every
    alternative has to exist, because a gate that fails when a line is present
    passes for ever once that line is reworded. Inside an alternative the text
    between regex operators is literal; runs shorter than eight characters say
    too little to be worth checking."""
    extended = "E" in flags or "P" in flags
    alternatives = re.split(r"(?<!\\)\|" if extended else r"\\\|", pattern)
    literals: list[str] = []
    for alternative in alternatives:
        if extended:
            # \\s, \\d, \\K and the like are operators, not escaped literals.
            alternative = re.sub(r"\\[sSdDwWbBK]", "(", alternative)
            parts = re.split(r"(?<!\\)(?:\.[*+?]?|\[[^\]]*\][*+?]?|[()^$*+?{}])", alternative)
        else:
            parts = re.split(r"(?<!\\)(?:\.\*|\[[^\]]*\]\*?|[\^$*])", alternative)
        for part in parts:
            literal = re.sub(r"\\(.)", r"\1", part)
            if len(literal.strip()) >= 8:
                literals.append(literal)
    return literals


def check_log_greps(err, good, root: Path = ROOT) -> None:
    """A script that greps the console log for a line restates text that C++
    writes. Each literal it looks for must still be in the sources. A pattern
    whose text is assembled at run time carries `# log-grep: runtime` on the
    line."""
    sources = "".join(
        path.read_text(encoding="utf-8", errors="replace")
        for directory in ("src", "uwp", "include")
        for path in sorted((root / directory).rglob("*"))
        if path.suffix in (".cpp", ".h")
    )
    checked = bad = 0
    for script in sorted((root / "scripts").glob("*.sh")) + sorted((root / "scripts").glob("*.py")):
        if script.name == "check-coherence.py":
            continue
        for number, line in enumerate(script.read_text(encoding="utf-8").splitlines(), 1):
            if LOG_GREP_RUNTIME in line:
                continue
            for match in LOG_GREP.finditer(line):
                for literal in log_grep_literals(match["flags"], match["pattern"]):
                    checked += 1
                    if literal not in sources:
                        bad += 1
                        err(f"scripts/{script.name}:{number} greps the log for {literal!r}, "
                            "which no source under src/, uwp/ or include/ writes")
    if not bad:
        good(f"log greps in scripts/ match text the sources write ({checked} literals)")


SDK_DECL = re.compile(r"\b(?:struct|class)\s+(\w+)\s*(?::[^{;]*)?\{")
SDK_MEMBER = re.compile(
    r"^(?:(?:virtual|static|inline|constexpr|const|mutable)\s+)*[\w:<>,*&\s]+?[\s*&](\w+)\s*(\(|=|\{|;|\[)")
SDK_FREE_FUNCTION = re.compile(r"^(?:(?:inline|static|constexpr|const)\s+)*[\w:<>,*&]+[\s*&]+(\w+)\s*\(")


def _sdk_body(text: str, start: int) -> str:
    """The text between the brace at |start| - 1 and its match."""
    depth, i = 1, start
    while depth and i < len(text):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return text[start:i - 1]


def _sdk_members(body: str) -> tuple[set[str], set[str]]:
    """Public data members and virtual functions declared at the top level of a
    struct or class body. Nested types, function bodies and anything after a
    private: or protected: label are skipped."""
    fields: set[str] = set()
    virtuals: set[str] = set()
    depth, public, pending = 0, True, ""
    for raw in body.splitlines():
        line = (pending + " " + re.sub(r"//.*", "", raw).strip()).strip()
        if line.count("(") > line.count(")"):
            pending = line  # a declaration continued on the next line
            continue
        pending = ""
        if depth == 0 and re.match(r"^(public|private|protected)\s*:", line):
            public = line.startswith("public")
        elif depth == 0 and public and line and not line.startswith(
                ("return", "using", "friend", "enum", "struct", "class", "template",
                 "typedef", "static_assert", "}", "#")):
            match = SDK_MEMBER.match(line)
            if match and not line.startswith(("explicit", "~")) and "operator" not in line:
                name, follow = match.groups()
                if follow == "(":
                    if line.startswith("virtual"):
                        virtuals.add(name)
                else:
                    fields.add(name)
        depth += line.count("{") - line.count("}")
    return fields, virtuals


def check_sdk_reference(err, good, root: Path = ROOT) -> None:
    """docs/sdk/ restates public structs and functions by hand. A struct shown
    there must list the same public data members and virtual functions as its
    header, and a function it declares must exist under include/xllama/."""
    headers = {}
    header_text = ""
    for path in sorted((root / "include/xllama").rglob("*.h")):
        text = path.read_text(encoding="utf-8")
        header_text += text
        for match in SDK_DECL.finditer(text):
            headers.setdefault(match[1], (path, _sdk_body(text, match.end())))
    checked = bad = 0
    for doc in sorted((root / "docs/sdk").glob("*.md")):
        rel = doc.relative_to(root)
        for block in re.findall(r"```cpp\n(.*?)```", doc.read_text(encoding="utf-8"), re.S):
            for match in SDK_DECL.finditer(block):
                name = match[1]
                if name not in headers:
                    bad += 1
                    err(f"{rel}: struct {name} is in no header under include/xllama/")
                    continue
                checked += 1
                path, body = headers[name]
                doc_fields, doc_virtuals = _sdk_members(_sdk_body(block, match.end()))
                fields, virtuals = _sdk_members(body)
                for kind, have, want in (("member", doc_fields, fields),
                                         ("virtual function", doc_virtuals, virtuals)):
                    missing, extra = sorted(want - have), sorted(have - want)
                    if missing or extra:
                        bad += 1
                        err(f"{rel}: {name} {kind}s differ from {path.relative_to(root)}"
                            f" (missing {missing}, not in the header {extra})")
            depth = 0
            for line in block.splitlines():
                stripped = re.sub(r"//.*", "", line).strip()
                if depth == 0:
                    match = SDK_FREE_FUNCTION.match(stripped)
                    if match and match[1] != "main" and not stripped.startswith(
                            ("return", "auto", "if", "for")):
                        checked += 1
                        if not re.search(rf"\b{re.escape(match[1])}\s*\(", header_text):
                            bad += 1
                            err(f"{rel}: {match[1]}() is declared in no header under include/xllama/")
                depth += stripped.count("{") - stripped.count("}")
    if not bad:
        good(f"docs/sdk/ matches include/xllama/ ({checked} structs and functions)")


EVIDENCE_ROOTS = ("docs/research/evidence", "docs/audit", "bench/results")


def check_evidence_self_contained(err, good, root: Path = ROOT) -> None:
    """A dated evidence bundle is replayed long after the tests and scripts it
    was made with have changed. Code stored in one must therefore not import a
    Python module from tests/ or scripts/, nor include a header from tests/,
    unless a copy sits beside it: the copy is what the receipt was made with."""
    import ast

    live_modules = {
        path.stem: directory
        for directory in ("tests", "scripts")
        for path in (root / directory).glob("*.py")
    }
    live_headers = {path.name for path in (root / "tests").glob("*.h")}
    checked = bad = 0
    for evidence in EVIDENCE_ROOTS:
        for path in sorted((root / evidence).rglob("*")):
            relative = path.relative_to(root).as_posix()
            if path.suffix == ".py":
                checked += 1
                try:
                    tree = ast.parse(path.read_text(encoding="utf-8"))
                except SyntaxError:
                    continue
                for node in ast.walk(tree):
                    names = []
                    if isinstance(node, ast.Import):
                        names = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                        names = [node.module]
                    for name in names:
                        module = name.split(".")[0]
                        if module in live_modules and not (path.parent / f"{module}.py").is_file():
                            bad += 1
                            err(f"{relative}:{node.lineno} imports {module} from "
                                f"{live_modules[module]}/, which changes with the checkout; "
                                "keep the copy the evidence was made with beside it")
            elif path.suffix in (".cpp", ".h", ".c"):
                checked += 1
                text = path.read_text(encoding="utf-8", errors="replace")
                for number, line in enumerate(text.splitlines(), 1):
                    match = re.match(r'\s*#\s*include\s+"([^"]+)"', line)
                    if not match:
                        continue
                    header = match[1]
                    if header in live_headers and not (path.parent / header).is_file():
                        bad += 1
                        err(f"{relative}:{number} includes {header} from tests/, which changes "
                            "with the checkout; keep the copy the evidence was made with beside it")
    if not bad:
        good(f"evidence bundles carry the test code they replay ({checked} files)")


def check_hardware_peaks(err, good, root: Path = ROOT) -> None:
    """bench/hardware-peaks.json validates and equals the uwp-constraints §14d table."""
    try:
        peaks = bench_roofline.load_peaks(root / "bench/hardware-peaks.json", root)
    except (OSError, ValueError) as exc:
        err(f"bench/hardware-peaks.json: {exc}")
        return
    doc = (root / "docs/uwp-constraints.md").read_text(encoding="utf-8")
    have = bench_roofline.extract_block(
        doc, bench_roofline.PEAKS_BEGIN, bench_roofline.PEAKS_END
    )
    want = bench_roofline.peaks_markdown(peaks)
    if have is None:
        err("uwp-constraints.md §14d has no hardware peaks block")
    elif have != want:
        err(
            "uwp-constraints.md §14d hardware peaks table differs from "
            "bench/hardware-peaks.json; expected:\n" + want
        )
    else:
        good("uwp-constraints §14d hardware peaks match bench/hardware-peaks.json")


CAPABILITY_BEGIN = "<!-- BEGIN CAPABILITY MATRIX -->"
CAPABILITY_END = "<!-- END CAPABILITY MATRIX -->"
CAPABILITY_COLUMNS = [
    "Area",
    "Capability",
    "Nominal spec",
    "Exposed by API",
    "App / Game",
    "Measured",
]
CAPABILITY_SKUS = ("Xbox Series S", "Xbox Series X")
# SKUs with no project receipt yet: every cell outside "Nominal spec" must be
# NOT_MEASURED or NOT_APPLICABLE. External operators' runs are not inputs to the
# matrix; a project receipt that fills a cell must also remove the SKU from here.
CAPABILITY_UNMEASURED_SKUS = frozenset({"Xbox Series X"})
CAPABILITY_AREAS = ("CPU", "GPU", "Memory", "Peaks", "Storage")
CAPABILITY_PEAKS_ANCHOR = "#14d--hardware-peaks-roofline-denominators"
# Peak rates live in bench/hardware-peaks.json (§14d); only Storage rows state a rate.
CAPABILITY_RAW_RATE = re.compile(
    r"\d\s*(?:[kmgtp]i?b(?:/s|ps)\b|[kmgtp]i?bit/s|[kmgtp]?flop(?:s\b|/s)|[gtp]ops\b)",
    re.IGNORECASE,
)
# Receipts: an App / Game value must link one; an unmeasured SKU must link none.
CAPABILITY_RECEIPT_DIRS = ("bench/results/", "docs/research/evidence/")
# Where a Nominal cell of an unmeasured SKU may point: the docs that cite the
# retail specifications, and the §14d peaks table that names their JSON paths.
CAPABILITY_NOMINAL_SOURCES = (
    ("docs/research/gpu-acceleration-baseline.md", "platform-evidence-boundary"),
    ("docs/technical-report.md", None),
    ("docs/uwp-constraints.md", CAPABILITY_PEAKS_ANCHOR.lstrip("#")),
)
# Text an unmeasured SKU's NOT_MEASURED / NOT_APPLICABLE cell may carry besides
# prose: section labels (§14d, H8), the API name D3D12, and `commands` that are not log tokens.
CAPABILITY_SECTION_LABEL = re.compile(r"§[\w.]+|\bH\d+\b|\bD3D12\b")
CAPABILITY_LOG_TOKEN = re.compile(r"=\s*-?\d|^\s*-?\d[\d.,]*\s*\w{0,4}\s*$")
MD_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


def _capability_link(target: str, doc: Path, root: Path, slug_cache: dict):
    """Resolve one matrix link: (repo-relative path, fragment, problem or None)."""
    if "://" in target or target.startswith("mailto:"):
        return None, "", f"links outside the repo ({target})"
    path_part, _, frag = target.partition("#")
    dest = (doc.parent / path_part).resolve() if path_part else doc.resolve()
    try:
        rel = dest.relative_to(root.resolve()).as_posix()
    except ValueError:
        return None, frag, f"links outside the repo ({target})"
    if not dest.exists():
        return None, frag, f"links a missing file ({target})"
    if frag and dest.suffix == ".md":
        if dest not in slug_cache:
            slug_cache[dest] = bench_roofline.heading_anchors(dest.read_text(encoding="utf-8"))
        if frag not in slug_cache[dest]:
            return rel, frag, f"links a missing heading ({target})"
    return rel, frag, None


def _capability_links(text: str, doc: Path, root: Path, slug_cache: dict):
    """All links in ``text`` as (repo-relative path, fragment); problems listed separately."""
    links, problems = [], []
    for target in MD_LINK.findall(text):
        rel, frag, problem = _capability_link(target, doc, root, slug_cache)
        if problem:
            problems.append(problem)
        if rel is not None:
            links.append((rel, frag))
    return links, problems


def _is_receipt(rel: str) -> bool:
    return rel.startswith(CAPABILITY_RECEIPT_DIRS)


def _capability_part_errors(
    part: str, area: str, sku: str, column: str, links: list
) -> tuple[str, list[str]]:
    """Classify one cell (or App/Game half) and return its grammar problems.
    ``links`` are the part's resolved (repo-relative path, fragment) pairs."""
    problems = []
    unmeasured = sku in CAPABILITY_UNMEASURED_SKUS
    if part.startswith("NOT_APPLICABLE"):
        kind = "na"
        rest = part[len("NOT_APPLICABLE") :]
        if rest and not rest.startswith(" — "):
            problems.append("NOT_APPLICABLE must stand alone or be followed by ' — reason'")
    elif part.startswith("NOT_MEASURED"):
        kind = "nm"
        rest = part[len("NOT_MEASURED") :]
        if not rest.startswith(" — ") or ("`" not in rest and not MD_LINK.search(rest)):
            problems.append(
                "NOT_MEASURED must be followed by ' — ' and the `command` or link that would fill it"
            )
    else:
        kind = "value"
        rest = ""
        if not MD_LINK.search(part):
            problems.append("a value must link where the repo establishes it")
        if area == "Peaks" and CAPABILITY_PEAKS_ANCHOR not in part:
            problems.append("a Peaks value must link §14d")
        if column == "App / Game" and not any(_is_receipt(rel) for rel, _ in links):
            problems.append(
                "an App / Game value must link its receipt under bench/results/ "
                "or docs/research/evidence/"
            )
        if unmeasured and column != "Nominal spec":
            problems.append(
                f"{sku} has no project receipt; only Nominal spec may hold a value "
                "(CAPABILITY_UNMEASURED_SKUS)"
            )
    if unmeasured:
        if any(_is_receipt(rel) for rel, _ in links):
            problems.append(f"{sku} has no project receipt; it must not link run evidence")
        if column == "Nominal spec":
            for rel, frag in links:
                if not any(
                    rel == path and (want is None or frag == want)
                    for path, want in CAPABILITY_NOMINAL_SOURCES
                ):
                    problems.append(
                        f"{sku} Nominal spec may cite only the retail-spec sources "
                        f"(CAPABILITY_NOMINAL_SOURCES), not {rel}#{frag}"
                    )
        if kind != "value":
            spans = re.findall(r"`([^`]*)`", rest)
            prose = re.sub(r"`[^`]*`", "", rest)
            prose = re.sub(r"\]\([^)]*\)", "]", prose)
            prose = CAPABILITY_SECTION_LABEL.sub("", prose)
            if re.search(r"\d", prose) or any(CAPABILITY_LOG_TOKEN.search(s) for s in spans):
                problems.append(
                    f"{sku} has no project receipt; a NOT_MEASURED or NOT_APPLICABLE cell "
                    "names the probe, not a figure or log value"
                )
    return kind, problems


def check_capability_matrix(err, good, root: Path = ROOT) -> None:
    """uwp-constraints §15: every cell is a linked value, NOT_MEASURED with its
    probe, or NOT_APPLICABLE; peak rates are referenced through §14d only."""
    doc = root / "docs/uwp-constraints.md"
    block = bench_roofline.extract_block(
        doc.read_text(encoding="utf-8"), CAPABILITY_BEGIN, CAPABILITY_END
    )
    if block is None:
        err("uwp-constraints.md §15 has no capability matrix block")
        return
    tables: dict[str, list[list[str]]] = {}
    sku = None
    for line in block.splitlines():
        if line.startswith("#"):
            sku = next((s for s in CAPABILITY_SKUS if s in line), None)
            if sku is None:
                err(f"capability matrix heading names no known SKU: {line!r}")
            elif sku in tables:
                err(f"capability matrix has two {sku} tables")
            else:
                tables[sku] = []
        elif line.startswith("|") and sku is not None:
            tables[sku].append([c.strip() for c in line.strip().strip("|").split("|")])
    missing = [s for s in CAPABILITY_SKUS if s not in tables]
    if missing:
        err(f"capability matrix has no table for {', '.join(missing)}")
        return
    slug_cache: dict = {}
    bad = 0
    counts: dict[str, dict[str, int]] = {}
    rows_by_sku: dict[str, list[tuple[str, str]]] = {}
    for sku, rows in tables.items():
        if len(rows) < 3 or rows[0] != CAPABILITY_COLUMNS:
            err(f"capability matrix {sku}: header must be {' | '.join(CAPABILITY_COLUMNS)}")
            bad += 1
            continue
        tally = {"value": 0, "nm": 0, "na": 0}
        keys = []
        for cells in rows[2:]:
            if len(cells) != len(CAPABILITY_COLUMNS):
                err(f"capability matrix {sku}: row has {len(cells)} cells: {cells[:2]}")
                bad += 1
                continue
            area, cap = cells[0], cells[1]
            keys.append((area, cap))
            where = f"capability matrix {sku} / {cap}"
            if area not in CAPABILITY_AREAS:
                err(f"{where}: area {area!r} is not one of {', '.join(CAPABILITY_AREAS)}")
                bad += 1
            for column, cell in zip(CAPABILITY_COLUMNS[2:], cells[2:]):
                if area != "Storage" and CAPABILITY_RAW_RATE.search(cell):
                    err(
                        f"{where} / {column}: states a GB/s, TFLOPS or TOPS figure; "
                        "peak rates live in bench/hardware-peaks.json (§14d)"
                    )
                    bad += 1
                for problem in _capability_links(cell, doc, root, slug_cache)[1]:
                    err(f"{where} / {column}: {problem}")
                    bad += 1
                if column == "App / Game":
                    halves = cell.split(" · ")
                    if len(halves) != 2 or not (
                        halves[0].startswith("App: ") and halves[1].startswith("Game: ")
                    ):
                        err(f"{where} / {column}: must read 'App: … · Game: …'")
                        bad += 1
                        continue
                    parts = [halves[0][len("App: ") :], halves[1][len("Game: ") :]]
                else:
                    parts = [cell]
                for part in parts:
                    links = _capability_links(part, doc, root, slug_cache)[0]
                    kind, problems = _capability_part_errors(part, area, sku, column, links)
                    tally[kind] += 1
                    for problem in problems:
                        err(f"{where} / {column}: {problem}")
                        bad += 1
        counts[sku] = tally
        rows_by_sku[sku] = keys
    first, *others = CAPABILITY_SKUS
    for other in others:
        if first in rows_by_sku and other in rows_by_sku and rows_by_sku[first] != rows_by_sku[other]:
            err(f"capability matrix: {other} rows differ from {first} rows")
            bad += 1
    if not bad:
        summary = "; ".join(
            f"{s} {c['value']} linked values, {c['nm']} NOT_MEASURED, {c['na']} NOT_APPLICABLE"
            for s, c in counts.items()
        )
        good(f"uwp-constraints §15 capability matrix: {summary}")


def tracked_files(root: Path, *patterns: str) -> list[str]:
    """Repo-relative paths git tracks under `root`, optionally by pathspec."""
    r = subprocess.run(
        ["git", "ls-files", *patterns], cwd=root, capture_output=True, text=True, check=False
    )
    return [rel for rel in r.stdout.splitlines() if rel]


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
        md_files = [
            rel for rel in tracked_files(root, "*.md", "*.markdown")
            if not rel.startswith("vendor/")
        ]
    anchors: dict[Path, set[str]] = {}
    broken, checked = [], 0
    for rel in sorted(md_files):
        doc = root / rel
        text = doc.read_text(encoding="utf-8")
        text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        text = re.sub(r"`[^`\n]*`", "", text)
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


_BRACES = re.compile(r"([\w./-]*)\{([\w.,-]+)\}([\w./-]*)")


def _expand_braces(text: str) -> str:
    # `2026-10-02-d2-h9-{cpu,gpu}.jsonl` names two files.
    return _BRACES.sub(
        lambda m: " ".join(m.group(1) + part + m.group(3) for part in m.group(2).split(",")), text
    )


_REFERRER_SUFFIXES = (
    ".md", ".json", ".py", ".sh", ".ps1", ".yml", ".yaml", ".html", ".txt", ".tex", ".cff",
    ".cpp", ".h",
)


def check_evidence_layout(err, good, root: Path = ROOT, files=None) -> None:
    """bench/results/ stays findable: campaigns explain themselves, and every
    entry is named by something outside it.

    docs/ has a reachability check; the evidence it cites had none, so a
    result nobody links is kept forever and found by nobody.
    """
    if files is None:
        files = tracked_files(root)
    prefix = "bench/results/"
    entries: dict[str, list[str]] = defaultdict(list)
    for rel in files:
        # A .gitkeep holds a download target open (results/profiles/); it is
        # not evidence.
        if rel.startswith(prefix) and not rel.endswith("/.gitkeep"):
            entries[rel[len(prefix):].split("/")[0]].append(rel)

    campaigns = {name for name, inside in entries.items() if inside != [prefix + name]}
    no_readme = {name for name in campaigns if f"{prefix}{name}/README.md" not in entries[name]}

    haystack: dict[str, str] = {}
    for rel in files:
        if rel.endswith(_REFERRER_SUFFIXES) and not rel.startswith(("llama.cpp/", "vendor/")):
            try:
                haystack[rel] = _expand_braces((root / rel).read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError):
                continue
    unreferenced = set()
    for name, inside in entries.items():
        stem = name if name in campaigns else name.rsplit(".", 1)[0]
        cite = re.compile(rf"(?<![\w.-]){re.escape(stem)}(?![\w-])")
        own = set(inside)
        if not any(cite.search(text) for rel, text in haystack.items() if rel not in own):
            unreferenced.add(name)

    problems = [
        f"bench/results/{name} has no README.md; say what was measured and how"
        for name in sorted(no_readme)
    ] + [
        f"bench/results/{name} is named by no doc, script or policy; "
        "link it from the doc that uses it"
        for name in sorted(unreferenced)
    ]
    for problem in problems:
        err(problem)
    if not problems:
        good(f"bench/results layout: {len(entries)} entries, {len(campaigns)} campaigns")


def check_weight_pins(err, warn, good, root: Path = ROOT, env=None) -> None:
    """Each summary `weights.pinned` is the UTC time of the commit that put its sha256
    into uwp/models/manifest.json (the generator rejects runs before it).

    Without full git history the check cannot run: that is an error under CI
    (`CI` or `GITHUB_ACTIONS` set; build-linux.yml unshallows first) and a
    warning only in a local shallow clone."""
    env = os.environ if env is None else env
    policy = json.loads((root / "bench/benchmark-summary.json").read_text(encoding="utf-8"))
    bindings = [r["weights"] for r in policy["rows"] if r.get("weights")]
    shallow = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--is-shallow-repository"],
        capture_output=True, text=True,
    ).stdout.strip()
    if shallow != "false":
        msg = f"weights.pinned not checked: git history unavailable ({shallow or 'no git'})"
        if env.get("CI") or env.get("GITHUB_ACTIONS"):
            err(msg + "; CI must fetch full history (git fetch --unshallow)")
        else:
            warn(msg)
        return
    bad = []
    cache: dict[str, str] = {}
    for binding in bindings:
        sha = binding["sha256"]
        if sha not in cache:
            log = subprocess.run(
                ["git", "-C", str(root), "log", "--reverse", "--format=%cI", "-S", sha,
                 "--", "uwp/models/manifest.json"],
                capture_output=True, text=True,
            ).stdout.split()
            first = bench_roofline.parse_utc(log[0]) if log else None
            cache[sha] = first.strftime("%Y-%m-%dT%H:%M:%SZ") if first else ""
        if binding.get("pinned") != cache[sha]:
            bad.append(f"{binding['catalogue']} pinned {binding.get('pinned')} != {cache[sha] or 'no commit'}")
    for msg in bad:
        err(f"benchmark-summary.json weights binding: {msg}")
    if not bad:
        good(f"benchmark-summary weights bindings match their catalogue pin commits ({len(bindings)})")



def upstream_pr_rows(text: str) -> list[str]:
    """Pull-request rows of the first table in text that has any, cells stripped.

    A row is a pull request when one of its cells links a GitHub `/pull/` URL,
    whatever the project. The scan stops at the first non-table line after
    that table, so the "Reported" issues table below it is left out.
    """
    rows: list[str] = []
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.lstrip().startswith("|") and "/pull/" in line:
            rows.append(" | ".join(cells))
        elif rows and not line.lstrip().startswith("|"):
            break
    return rows


def _python_test_groups(path: Path) -> dict[str, list[str]]:
    """tests/python-tests.txt through the runner's own parser, so the check and
    scripts/run-python-tests.py cannot read the file differently."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_python_tests", ROOT / "scripts/run-python-tests.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_groups(path)


def check_python_tests_in_ci(err, good, root: Path = ROOT) -> None:
    """Every tests/test_*.py is listed in tests/python-tests.txt, in a group a
    workflow runs, or registered with ctest.

    The Python tests run by group (scripts/run-python-tests.py <group>), and
    the group file is the one list: a module nobody lists never runs (two sat
    unlisted until 1 December 2026), and a second list in a workflow made every
    new module a merge conflict (#1023).
    """
    problems = 0
    report = err

    def err(message: str) -> None:  # count what this check reports
        nonlocal problems
        problems += 1
        report(message)

    listing = root / "tests/python-tests.txt"
    groups: dict[str, list[str]] = {}
    if listing.is_file():
        try:
            groups = _python_test_groups(listing)
        except ValueError as exc:
            err(str(exc))
            return
    listed = {m for modules in groups.values() for m in modules}
    ctest = root / "tests/CMakeLists.txt"
    ctest_text = ctest.read_text(encoding="utf-8") if ctest.is_file() else ""
    for p in sorted((root / "tests").glob("test_*.py")):
        path = f"tests/{p.name}"
        in_ctest = re.search(rf"(?<![\w./-]){re.escape(path)}(?![\w.])", ctest_text)
        if path not in listed and not in_ctest:
            err(f"{path} is in no group and not in ctest: add a line for it to "
                "tests/python-tests.txt")
    for path in sorted(listed):
        if not (root / path).is_file():
            err(f"tests/python-tests.txt lists {path}, which does not exist")
    run_groups: set[str] = set()
    for wf in sorted((root / ".github/workflows").glob("*.yml")):
        text = wf.read_text(encoding="utf-8")
        for line in text.splitlines():
            m = re.search(r"run-python-tests\.py\s+(.*)", line)
            if m:
                run_groups.update(t for t in m.group(1).split() if not t.startswith("-"))
            if re.search(r"-m\s+unittest\s+.*tests/test_\w+\.py", line):
                err(f".github/workflows/{wf.name} runs test modules by name: use "
                    "scripts/run-python-tests.py <group> so tests/python-tests.txt stays "
                    "the one list")
    for name in sorted(set(groups) - run_groups):
        err(f"tests/python-tests.txt group {name} is run by no workflow")
    for name in sorted(run_groups - set(groups)):
        err(f"a workflow runs the Python test group {name}, which tests/python-tests.txt "
            "does not define")
    if problems == 0:
        good(f"every tests/test_*.py runs: {len(listed)} in tests/python-tests.txt "
             f"({len(groups)} groups, each run by a workflow) or in ctest")


def check_build_preset_jobs(err, good, root: Path = ROOT) -> None:
    """No build preset asks for unbounded parallelism.

    `"jobs": 0` makes `cmake --build --preset` run `make -j` with no limit, which
    ran the CI runner out of memory on the llama.cpp v0.8.0 tree (#741). Leave
    `jobs` out (the generator's default) or give a positive count, and pass
    `-j`/`--parallel` where a bounded parallel build is wanted.
    """
    presets = json.loads((root / "CMakePresets.json").read_text(encoding="utf-8"))
    bad = [p.get("name", "?") for p in presets.get("buildPresets", [])
           if "jobs" in p and not (isinstance(p["jobs"], int) and p["jobs"] > 0)]
    for name in bad:
        err(f"CMakePresets.json build preset {name}: jobs <= 0 means unbounded make -j; "
            "leave jobs out or set a positive count")
    if not bad:
        good("CMakePresets.json build presets set no unbounded job count")


def check_upstream_table(err, good, root: Path = ROOT) -> None:
    """docs/upstream.md owns the upstream pull-request table; the README links it.

    The README carried a second copy of the table until December 2026. A copy
    drifts, so the README now keeps no upstream rows at all, only a link.
    """
    readme = (root / "README.md").read_text(encoding="utf-8")
    owner = (root / "docs/upstream.md").read_text(encoding="utf-8")
    owner_rows = upstream_pr_rows(owner)
    readme_rows = upstream_pr_rows(readme)
    if not owner_rows:
        err("docs/upstream.md has no upstream pull-request table")
    elif readme_rows:
        err(
            f"README repeats {len(readme_rows)} upstream pull-request row(s); "
            "docs/upstream.md owns them, so link it instead of copying"
        )
    elif "](docs/upstream.md)" not in readme:
        err("README does not link docs/upstream.md")
    else:
        good(f"upstream table lives only in docs/upstream.md ({len(owner_rows)} PRs), README links it")


def check_vendored_sources(err, good, root: Path = ROOT) -> None:
    """Vendored third-party sources match their pins (vendor/*/SHA256SUMS).

    A SHA256SUMS line names a file in its directory. When the file is in the
    tree (md4c's sources) its sha256 must match; when it is not (the patched
    ORT / GenAI DLLs, downloaded at build time) the line is a download pin and
    is checked where the download happens. Every C or C++ source under vendor/
    must have a line, so nothing third-party is compiled unpinned."""
    vendor = root / "vendor"
    if not vendor.is_dir():
        return
    checked = 0
    for sums in sorted(vendor.glob("*/SHA256SUMS")):
        pins = {}
        for line in sums.read_text(encoding="utf-8").splitlines():
            m = re.match(r"([0-9a-f]{64})\s+\*?(\S.*)$", line.strip())
            if m:
                pins[m.group(2)] = m.group(1)
        for name, want in sorted(pins.items()):
            path = sums.parent / name
            if not path.is_file():
                continue
            got = hashlib.sha256(path.read_bytes()).hexdigest()
            rel = path.relative_to(root)
            if got != want:
                err(f"{rel}: sha256 {got} is not its pin {want} in {sums.relative_to(root)}")
            checked += 1
        for src in sorted(sums.parent.rglob("*")):
            if src.suffix in (".c", ".h", ".cpp", ".hpp") and \
                    str(src.relative_to(sums.parent)) not in pins:
                err(f"{src.relative_to(root)}: vendored source not pinned in "
                    f"{sums.relative_to(root)}")
    for src in sorted(vendor.rglob("*")):
        if src.suffix in (".c", ".h", ".cpp", ".hpp") and not (src.parent / "SHA256SUMS").is_file():
            err(f"{src.relative_to(root)}: vendored source with no SHA256SUMS beside it")
    good(f"vendored sources match their SHA256SUMS pins ({checked} files)")


def check_readme_release_notes(ver: str, err, good, root: Path = ROOT) -> None:
    """README links the release notes of the version the manifest ships."""
    readme = (root / "README.md").read_text(encoding="utf-8")
    # Markdown link targets only: a path in inline code or prose is not a link.
    linked = sorted(set(re.findall(r"\]\((?:\./)?docs/releases/v(\d+\.\d+\.\d+)\.md\)", readme)))
    if linked != [ver]:
        err(
            f"README links release notes {['v' + v for v in linked] or 'none'}, "
            f"the manifest ships {ver}: link docs/releases/v{ver}.md"
        )
    elif not (root / f"docs/releases/v{ver}.md").exists():
        err(f"README links docs/releases/v{ver}.md, which does not exist")
    else:
        good(f"README links the v{ver} release notes")


def check_catalogue(err, good, root: Path = ROOT):
    """Catalogue."""
    manifest = json.loads(
        (root / "uwp/models/manifest.json").read_text(encoding="utf-8")
    )
    cat = {e["name"]: e for e in manifest["models"]}
    good(f"manifest models: {len(cat)}")

    # Withdrawn from the downloadable catalogue. Receipts stay in benches /
    # model-matrix; /api/pull and in-app download must not offer them.
    # SSOT is include/xllama/withdrawn_models.h (kWithdrawnModelIds).
    withdrawn_h = (root / "include/xllama/withdrawn_models.h").read_text(
        encoding="utf-8"
    )
    withdrawn_block = re.search(
        r"kWithdrawnModelIds\[\]\s*=\s*\{([^}]+)\}", withdrawn_h
    )
    if not withdrawn_block:
        err("kWithdrawnModelIds not found in withdrawn_models.h")
        bench_only_models: set[str] = set()
    else:
        bench_only_models = set(re.findall(r'"([^"]+)"', withdrawn_block.group(1)))
        if not bench_only_models:
            err("kWithdrawnModelIds is empty")
    still_listed = sorted(n for n in bench_only_models if n in cat)
    if still_listed:
        err(
            "catalogue still lists withdrawn model(s) (not downloadable): "
            + ", ".join(still_listed)
        )
    else:
        good(
            "catalogue omits withdrawn models: " + ", ".join(sorted(bench_only_models))
        )
    check_withdrawn_ids_not_live(bench_only_models, err, good)
    check_manifest_comments_carry_no_figures(cat, err, good)
    check_catalogue_measurements(cat, benchmark_rows_with_hosts(root), err, good)
    check_no_models_in_package(err, good, root)

    sizes = {
        n: sum(f.get("approx_bytes") or 0 for f in e.get("files", []))
        for n, e in cat.items()
    }

    # Re-hosted models-v1 builds must ship a pinned licence file (LFM pattern).
    # sha256 must equal the exact bytes committed under LICENSES/.
    license_dir = root / "LICENSES"
    license_by_sha = {}
    if license_dir.is_dir():
        for p in license_dir.iterdir():
            if p.is_file() and p.name != "SOURCES.md":
                license_by_sha[hashlib.sha256(p.read_bytes()).hexdigest()] = p.name
    models_v1 = "https://github.com/gianlucamazza/xllama/releases/download/models-v1"
    hosted = [n for n, e in cat.items() if e.get("hf_base_url") == models_v1]
    expect_hosted = {
        "smollm2-360m-cpu-int4",
        "smollm2-360m-dml-fp16-v2",
        "smollm2-1.7b-cpu-int4",
        "qwen35-0.8b",
        "sd-turbo-fp16",
        "whisper-base-cpu-fp32",
        "whisper-small-dml-fp16",
        "rerank-bge-v2-m3",
    }
    if set(hosted) != expect_hosted:
        err(f"models-v1 catalogue set {sorted(hosted)} != {sorted(expect_hosted)}")
    for name in hosted:
        file_list = cat[name].get("files", [])
        files = {f.get("filename"): f for f in file_list}
        lic = files.get("LICENSE")
        if not lic:
            err(f"manifest {name} missing LICENSE files[] entry")
            continue
        if not file_list or file_list[0].get("filename") != "LICENSE":
            err(f"manifest {name} LICENSE must be first in files[]")
        if (lic.get("role") or "") != "licence":
            err(f"manifest {name} LICENSE files[].role must be licence")
        sha = lic.get("sha256") or ""
        if sha not in license_by_sha:
            err(f"manifest {name} LICENSE sha256 not in LICENSES/")
        remote = lic.get("remote") or lic.get("filename")
        if remote == "LICENSE":
            err(f"manifest {name} LICENSE remote must be a unique models-v1 asset")
        notice = files.get("NOTICE")
        if not notice:
            err(f"manifest {name} missing NOTICE files[] entry")
        elif (notice.get("sha256") or "") not in license_by_sha:
            err(f"manifest {name} NOTICE sha256 not in LICENSES/")
        elif len(file_list) < 2 or file_list[1].get("filename") != "NOTICE":
            err(f"manifest {name} NOTICE must follow LICENSE in files[]")
        elif (notice.get("role") or "") != "notice":
            err(f"manifest {name} NOTICE files[].role must be notice")
        else:
            remote_n = notice.get("remote") or notice.get("filename")
            if remote_n == "NOTICE":
                err(f"manifest {name} NOTICE remote must be a unique models-v1 asset")
    if hosted and license_by_sha:
        good("models-v1 licence files pinned to LICENSES/")

    # Every LICENSE / NOTICE pin must declare files[].role so verification is
    # data-driven (#370). Other filenames may omit role (documented default).
    for name, e in cat.items():
        for f in e.get("files", []):
            fn = f.get("filename") or ""
            role = f.get("role") or ""
            if fn == "LICENSE" and role != "licence":
                err(f"manifest {name} LICENSE files[].role must be licence")
            if fn == "NOTICE" and role != "notice":
                err(f"manifest {name} NOTICE files[].role must be notice")
            if role and role not in (
                "weight",
                "data",
                "licence",
                "license",
                "notice",
                "sidecar",
            ):
                err(f"manifest {name} files[] {fn} has unknown role {role!r}")
            fn_l = fn.lower().replace("\\", "/")
            if role in ("sidecar", "licence", "license", "notice") and (
                fn_l.endswith(".gguf")
                or fn_l.endswith(".onnx")
                or fn_l.endswith(".onnx.data")
                or fn_l.endswith(".bin")
            ):
                err(
                    f"manifest {name} files[] {fn} is a weight file; "
                    f"role {role!r} is not allowed"
                )
    return cat, sizes, license_dir, bench_only_models


def check_code_defaults(cat, license_dir, err, good, root: Path = ROOT):
    """Code defaults."""
    mp = mainpage_sources()
    taesd_license = license_dir / "madebyollin-taesd-LICENSE"
    if taesd_license.is_file():
        taesd_sha = hashlib.sha256(taesd_license.read_bytes()).hexdigest()
        if "sd-turbo-fp16_taesd_LICENSE" not in mp or taesd_sha not in mp:
            err("MainPage.cpp TAESD overlay missing pinned MIT licence download")
        else:
            taesd_init = mp.find("taesd_vae{")
            lic_pos = mp.find("TAESD_LICENSE", taesd_init)
            vae_pos = mp.find("vae_decoder/model.onnx", taesd_init)
            if taesd_init < 0 or lic_pos < 0 or vae_pos < 0 or lic_pos > vae_pos:
                err("MainPage.cpp TAESD overlay must fetch MIT licence before the VAE")
            else:
                good("TAESD overlay downloads pinned MIT licence")
    # No model is a default (#1064): the app must not name a chat model to set
    # up on its own. The recommendation is catalogue data, checked above.
    for name in ("DefaultChatModelId", "kStoreDefaultChatModelId"):
        hits = [
            str(path.relative_to(root))
            for path in [*(root / "uwp").glob("*.cpp"), *(root / "uwp").glob("*.h"),
                         *(root / "include/xllama").glob("*.h")]
            if name in path.read_text(encoding="utf-8", errors="replace")
        ]
        if hits:
            err(f"{name} is back (no model is a default): " + ", ".join(sorted(hits)))
            break
    else:
        good("no default chat model in uwp/ or include/xllama/")

    mh = (root / "uwp/MainPage.h").read_text(encoding="utf-8")
    ash = (root / "include/xllama/app_settings.h").read_text(encoding="utf-8")
    mg = re.search(r'kDefaultGpuModel\[\]\s*=\s*"([^"]+)"', ash)
    if not mg:
        err("kDefaultGpuModel not found in app_settings.h")
    elif mg.group(1) not in cat:
        err(f"kDefaultGpuModel {mg.group(1)} not in manifest")
    else:
        good(f"routing gpu_model={mg.group(1)}")

    rp = (root / "include/xllama/routing_policy.h").read_text(encoding="utf-8")
    if 'gpu_model == "smollm2-360m-dml-fp16-v2"' not in rp:
        err("dml_text_model_ok must allow only -v2")
    else:
        good("dml allowlist = smollm2-360m-dml-fp16-v2")
    mth = re.search(r"token_threshold\s*=\s*(\d+)", rp)
    if not mth or int(mth.group(1)) != 1550:
        err(f"token_threshold expected 1550, got {mth.group(1) if mth else None}")
    else:
        good("token_threshold=1550")
    return mh


def check_nuget_pins(err, good, root: Path = ROOT):
    """Pins."""
    pins = dict(
        re.findall(
            r'id="([^"]+)" version="([^"]+)"',
            (root / "uwp/packages.config").read_text(encoding="utf-8"),
        )
    )
    expect_pins = {
        "Microsoft.ML.OnnxRuntimeGenAI.DirectML": "0.14.1",
        "Microsoft.ML.OnnxRuntime.DirectML": "1.24.4",
        "Microsoft.AI.DirectML": "1.15.4",
    }
    for k, v in expect_pins.items():
        if pins.get(k) != v:
            err(f"packages.config {k}={pins.get(k)} expected {v}")
        else:
            good(f"pin {k}={v}")

    rec = (root / "docs/recommended-config.md").read_text(encoding="utf-8")
    vl = (root / "docs/vendor-lifecycle-plan.md").read_text(encoding="utf-8")
    for v in ("0.14.1", "1.24.4", "1.15.4"):
        if v not in rec:
            err(f"recommended-config missing pin {v}")
    # vendor-lifecycle-plan.md must carry the GenAI and ORT pins; DirectML may
    # appear only in packages.config and recommended-config.md.
    if "0.14.1" not in vl or "1.24.4" not in vl:
        err("vendor-lifecycle missing GenAI/ORT pins")
    else:
        good("docs pin tables agree with packages.config")


def check_package_identity(err, good, root: Path = ROOT):
    """Package identity: Store placeholders, shared semantic version."""
    # The Store SKU injects Identity Name / Publisher / PublisherDisplayName
    # at build time (scripts/inject-store-identity.py). The committed Store
    # file must stay placeholders. Major.Minor.Build still has to match the
    # Dev manifest so one release is not two versions; Store revision stays 0.
    def appx_version_parts(rel: str) -> tuple[str, str, str, str] | None:
        text = (root / rel).read_text(encoding="utf-8")
        block = re.search(r"<Identity\b([^>]*)/?>", text)
        if not block:
            return None
        version = re.search(r'\bVersion="(\d+)\.(\d+)\.(\d+)\.(\d+)"', block.group(1))
        if not version:
            return None
        return version.group(1), version.group(2), version.group(3), version.group(4)

    store_check = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/inject-store-identity.py"),
            "--check",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if store_check.returncode != 0:
        first = (store_check.stderr or store_check.stdout).strip().splitlines()
        err(
            "Store manifest identity is not placeholders-only"
            + (f": {first[0]}" if first else "")
        )
    else:
        good("Store manifest Identity is placeholders (injected at build time)")

    dev_ver = appx_version_parts("uwp/AppxManifest.xml")
    store_ver = appx_version_parts("uwp/AppxManifest.store.xml")
    if dev_ver is None or store_ver is None:
        err("AppxManifest.xml / AppxManifest.store.xml: no Identity Version")
    else:
        if store_ver[3] != "0":
            err(
                "Store Identity Version revision (fourth part) must be 0 "
                f"(found {'.'.join(store_ver)})"
            )
        if store_ver[:3] != dev_ver[:3]:
            err(
                "Store manifest Major.Minor.Build "
                f"{'.'.join(store_ver[:3])} differs from AppxManifest.xml "
                f"{'.'.join(dev_ver[:3])} (bump both together)"
            )
        else:
            good(
                "Store and Dev manifests share Major.Minor.Build "
                f"{'.'.join(dev_ver[:3])} (Store revision stays 0)"
            )


def check_version(err, warn, good, root: Path = ROOT):
    """Version."""
    ver = re.search(
        r'Version="(\d+\.\d+\.\d+)\.(\d+)"',
        (root / "uwp/AppxManifest.xml").read_text(encoding="utf-8"),
    )
    if not ver:
        err("AppxManifest Version missing")
    else:
        # Derive the expected version from the manifest instead of hardcoding
        # it: a pinned literal here goes stale at the next release and the
        # warning it emits is about itself, not about the docs.
        roadmap_head = (root / "ROADMAP.md").read_text(encoding="utf-8")[:2000]
        if f"**{ver.group(1)}.0**" not in roadmap_head:
            warn(f"Appx semantic {ver.group(1)} not in the ROADMAP head (bump it)")
        else:
            good(f"ROADMAP states the shipping version {ver.group(1)}.0")
        check_readme_release_notes(ver.group(1), err, good, root)

        # --- the published demo is what the capture actually produced ---
        #
        # The README linked a v1.2.0 demo while the product shipped 1.5.2.
        # Nothing caught it because nothing was looking. Two rules, both cheap:
        #
        #   ERR  — the README cites a version the demo manifest does not claim.
        #          That is someone editing the link by hand, or a capture that
        #          never happened, and it is unambiguous either way.
        #   WARN — the demo is two or more minors behind the manifest. That is
        #          drift rather than error: a release can legitimately ship
        #          before someone re-records, but not indefinitely.
        #
        # demo-manifest.json is written by scripts/capture-demo-video.sh, so the
        # ERR case cannot be satisfied by editing prose — only by capturing.
        demo_manifest = root / "docs/screenshots/demo-manifest.json"
        readme_text = (root / "README.md").read_text(encoding="utf-8")
        # The cited version is read off the ARTEFACT the README references, not
        # off a prose label: `xllama-demo-v1.5.2.gif` / `.mp4`. The earlier form
        # parsed "**Demo:** ... (v1.5.2)", which broke the moment the link became
        # an embedded image — and a bold label is a weaker anchor anyway, since
        # it can agree with the manifest while pointing at another file.
        cited = re.search(r"xllama-demo-v(\d+\.\d+\.\d+)\.(?:gif|mp4)", readme_text)
        if not demo_manifest.exists():
            if cited:
                err(
                    f"README cites a v{cited.group(1)} demo but "
                    "docs/screenshots/demo-manifest.json does not exist — "
                    "regenerate it with scripts/capture-demo-video.sh"
                )
            else:
                good("no demo manifest and no demo claim in the README")
        else:
            dm = json.loads(demo_manifest.read_text(encoding="utf-8"))
            dm_ver = str(dm.get("version", ""))
            dm_short = ".".join(dm_ver.split(".")[:3])
            if not cited:
                # The README may drop an old capture (the v1.5.6 recording was
                # dropped once newer media landed); the manifest then stays the
                # capture record for docs/screenshots, and nothing is cited.
                good(
                    f"README cites no captured demo; v{dm_short} stays in docs/screenshots"
                )
            elif cited.group(1) != dm_short:
                err(
                    f"README cites demo v{cited.group(1)}, manifest recorded "
                    f"v{dm_short} — the link was edited by hand, or the capture "
                    "was never run"
                )
            else:
                # ...and the link must point at the file the capture produced,
                # not merely at a matching version. Nearly shipped: the README
                # was updated, the version agreed, and the URL pointed at an
                # asset that had never been uploaded — a 404 on the front page.
                # Whether the asset EXISTS is a network fact this check cannot
                # know by design (it runs offline); that the filename agrees is
                # the half that can be checked here.
                dm_file = str(dm.get("file", ""))
                if dm_file and dm_file not in readme_text:
                    err(
                        f"README demo link does not reference {dm_file}, the file "
                        "the capture produced"
                    )
                else:
                    good(f"README demo link matches the captured demo (v{dm_short})")
                # GitHub renders a bare user-attachments URL as its native video
                # player. Verify that URL offline; the attachment availability
                # itself remains an external check.
                if not re.search(
                    r"https://github\.com/user-attachments/assets/[A-Za-z0-9-]+",
                    re.sub(r"<!--.*?-->", "", readme_text, flags=re.S),
                    flags=re.I,
                ):
                    err(
                        "README does not expose a GitHub user-attachments video"
                    )
                else:
                    good("README exposes the demo through a GitHub video player")

                dm_gif = str(dm.get("gif", ""))
                if dm_gif:
                    gif_path = root / "docs/screenshots" / dm_gif
                    if not gif_path.exists():
                        err(
                            f"demo-manifest.json records {dm_gif} but "
                            f"docs/screenshots/{dm_gif} is not in the tree"
                        )
                    else:
                        good(f"legacy demo GIF is present ({dm_gif})")
                cur = [int(x) for x in ver.group(1).split(".")]
                got = [int(x) for x in dm_short.split(".")]
                # Distance in minors, treating a major bump as far behind.
                behind = (cur[0] - got[0]) * 100 + (cur[1] - got[1])
                if behind >= 2:
                    warn(
                        f"the demo is v{dm_short} against a shipping "
                        f"{ver.group(1)} — re-record before it is cited as current"
                    )
        good(f"Appx Version={ver.group(0)}")


def check_build_wiring(err, good, root: Path = ROOT):
    """Build wiring."""
    cmake = (root / "CMakeLists.txt").read_text(encoding="utf-8")
    vcx = (root / "uwp/xllama.vcxproj").read_text(encoding="utf-8")
    tcm = (root / "tests/CMakeLists.txt").read_text(encoding="utf-8")
    for label, blob, needle in [
        ("CMakeLists", cmake, "personalize.cpp"),
        ("vcxproj", vcx, "personalize.cpp"),
        ("tests CMake", tcm, "test_personalize.cpp"),
        ("CMake DEVICE_TRAIN", cmake, "XLLAMA_DEVICE_TRAIN=1"),
        ("vcxproj DEVICE_TRAIN", vcx, "XLLAMA_DEVICE_TRAIN"),
    ]:
        if needle not in blob:
            err(f"{label} missing {needle}")
        else:
            good(f"{label} has {needle}")


def check_api_routes(err, good, root: Path = ROOT):
    """API routes."""
    # The route table is api_route.h; api-server.cpp switches on its result.
    # The table and the routes table of api-endpoint.md hold the same method
    # and path pairs, in both directions, and every ApiRoute value that names a
    # handler has an entry (a value without one would be unreachable).
    route_h = (root / "include/xllama/api_route.h").read_text(encoding="utf-8")
    api_doc = (root / "docs/api-endpoint.md").read_text(encoding="utf-8")
    route_rows = re.findall(
        r'\{"(GET|POST|DELETE)", "([^"]+)", ApiRoute::(\w+)\}', route_h
    )
    if not route_rows:
        err("api_route.h: no kApiRoutes entry found")
    table_pairs = {(method, path) for method, path, _ in route_rows}
    doc_pairs: set[tuple[str, str]] = set()
    for method, cell in re.findall(
        r"^\| `(GET|POST|DELETE)`\s*\| ([^|]+)\|", api_doc, flags=re.MULTILINE
    ):
        for path in re.findall(r"`(/[^`]*)`", cell):
            doc_pairs.add((method, path))
    for method, path in sorted(table_pairs - doc_pairs):
        err(f"api-endpoint.md routes table missing {method} {path} (api_route.h has it)")
    for method, path in sorted(doc_pairs - table_pairs):
        err(f"api_route.h missing {method} {path} (api-endpoint.md documents it as served)")
    enum_body = re.search(r"enum class ApiRoute \{(.*?)\};", route_h, flags=re.DOTALL)
    enum_values = (
        re.findall(r"^\s*(\w+),", enum_body.group(1), flags=re.MULTILINE)
        if enum_body
        else []
    )
    if not enum_values:
        err("api_route.h: enum class ApiRoute not found")
    routed = {route for _, _, route in route_rows}
    for value in enum_values:
        if value not in ("NotFound", "Preflight") and value not in routed:
            err(f"ApiRoute::{value} has no kApiRoutes entry: its handler is unreachable")
    # A tripwire, not a proof: it sees the spelling the dispatcher used before
    # the table (req.path ==), not every way to compare a path.
    api_server = (root / "uwp/api-server.cpp").read_text(encoding="utf-8")
    if "resolve_api_route(" not in api_server or "req.path ==" in api_server:
        err("api-server.cpp must dispatch through resolve_api_route (api_route.h)")
    good("API routes code↔docs")

    vas = (root / "scripts/validate-api.sh").read_text(encoding="utf-8")
    for mode in ("spike", "chat", "stream", "admission", "prefs", "train", "all"):
        if mode not in vas:
            err(f"validate-api.sh missing mode {mode}")
    good("validate-api modes")
    return api_doc


def check_lan_api_defaults(api_doc, err, good, root: Path = ROOT):
    """LAN API defaults: the headers own them, harnesses and docs follow."""
    # kDefaultApiPort (api_port.h) and kClientGoneRecoveryLimit (sse.h) reach
    # the scripts through scripts/lan_api_defaults.py. A harness that builds the
    # console URL with the literal port ignores API_PORT, and a doc that states
    # another port or recovery limit describes a build that does not exist.
    sys.path.insert(0, str(root / "scripts"))
    import lan_api_defaults  # noqa: E402

    port = lan_api_defaults.DEFAULT_API_PORT
    limit_s = lan_api_defaults.RECOVERY_LIMIT_S
    literal_url = re.compile(r"XBOX_IP\W{0,4}:" + str(port) + r"\b")
    hardcoded = sorted(
        str(p.relative_to(root))
        for p in (root / "scripts").iterdir()
        if p.suffix in (".sh", ".py") and literal_url.search(p.read_text(encoding="utf-8"))
    )
    if hardcoded:
        err(
            f"LAN harnesses build the console URL with the literal port {port} "
            f"(use API_PORT via scripts/lan-api-defaults.sh or lan_api_defaults.py): "
            + ", ".join(hardcoded)
        )
    else:
        good("LAN harnesses read the API port from API_PORT / api_port.h")
    stated_port = re.search(r"api-port\.txt` if present, else \*\*(\d+)\*\*", api_doc)
    if not stated_port or int(stated_port.group(1)) != port:
        err(f"api-endpoint.md: the default port must be stated as kDefaultApiPort ({port})")
    stated_limits = [int(n) for n in re.findall(r"`kClientGoneRecoveryLimit`\D{0,40}?(\d+) s\b", api_doc)]
    if not stated_limits or any(n != limit_s for n in stated_limits):
        err(
            f"api-endpoint.md: kClientGoneRecoveryLimit is {limit_s} s; the doc states "
            f"{stated_limits or 'nothing'}"
        )
    if stated_port and int(stated_port.group(1)) == port and stated_limits and all(
        n == limit_s for n in stated_limits
    ):
        good(f"api-endpoint.md states port {port} and recovery limit {limit_s} s")


def check_personalize(err, good, root: Path = ROOT):
    """Personalize."""
    ph = (root / "include/xllama/personalize.h").read_text(encoding="utf-8")
    for val in (
        "training/samples.jsonl",
        "training/out/personalized",
        "training/base-f16.gguf",
        "personalized",
    ):
        if val not in ph:
            err(f"personalize.h missing {val}")
    ib = (root / "uwp/inference-bridge.h").read_text(encoding="utf-8")
    if "run_train_job_localized" not in ib:
        err("run_train_job_localized not in inference-bridge.h")
    if "StartPersonalizeTrain" not in (root / "uwp/MainPage.h").read_text(
        encoding="utf-8"
    ):
        err("StartPersonalizeTrain missing from MainPage.h")
    good("personalize surface OK")


def check_sampling_shared(mh, err, good, root: Path = ROOT):
    """Sampling shared."""
    # The GUI holds only the user's values and resolves a turn through the same
    # layers as the LAN API (model_sampling.h), never its own default numbers.
    model_cpp = (root / "uwp/mainpage-model.cpp").read_text(encoding="utf-8")
    api_cpp = (root / "uwp/api-server.cpp").read_text(encoding="utf-8")
    if "SamplingOverrides m_sampling" not in mh:
        err("MainPage must hold the user's sampling as SamplingOverrides")
    elif "resolve_sampling(" not in model_cpp or "resolve_sampling(" not in api_cpp:
        err("GUI and LAN API must both resolve sampling through model_sampling.h")
    else:
        good("GUI and API resolve sampling through model_sampling.h")


def check_pillars_separate(err, good, root: Path = ROOT):
    """Pillars separate."""
    inf = (root / "src/bridge/inference.cpp").read_text(encoding="utf-8")
    if "run_device_train" in inf:
        err("device train must not be called from inference.cpp")
    else:
        good("inference/train pillars separate")


def check_doc_script_references(err, good, root: Path = ROOT):
    """Scripts referenced by docs."""
    script_refs: set[str] = set()
    for path in list((root / "docs").glob("*.md")) + [
        root / "README.md",
        root / "AGENTS.md",
        root / "training/README.md",
        root / "bench/README.md",
    ]:
        if not path.exists():
            continue
        for m in re.finditer(
            r"scripts/([A-Za-z0-9_./-]+\.(?:sh|py|ps1))", path.read_text()
        ):
            script_refs.add(m.group(1))
    missing = [s for s in sorted(script_refs) if not (root / "scripts" / s).exists()]
    if missing:
        for s in missing:
            err(f"doc references missing scripts/{s}")
    else:
        good(f"{len(script_refs)} script refs resolve")


def check_training_jobs(err, warn, good, root: Path = ROOT):
    """Training jobs (optional CLI)."""
    cli = next(
        (
            p
            for p in (
                root / "build/linux-test/bin/xllama-cli",
                root / "build/linux-release/bin/xllama-cli",
            )
            if p.exists()
        ),
        None,
    )
    if cli:
        # training/jobs/ holds only TrainingJob JSON.
        for job in sorted((root / "training/jobs").glob("*.json")):
            r = subprocess.run(
                [str(cli), "--validate-train-job", str(job)],
                capture_output=True,
                text=True,
                cwd=root,
            )
            if r.returncode != 0:
                err(f"invalid job {job.name}: {(r.stderr or r.stdout)[:160]}")
            else:
                good(f"job OK {job.name}")
    else:
        warn("xllama-cli not built — skip job validation")


def check_bridge_sources(err, good, root: Path = ROOT):
    """The two build systems list the same bridge sources."""
    # CMakeLists.txt builds the host library and the tests; uwp/xllama.vcxproj
    # builds the console app. They share src/bridge/ but keep separate lists, so
    # adding a source to one and not the other compiles and then fails at LINK —
    # on CI, on Windows, twenty minutes later. That is exactly what happened when
    # autopilot.cpp was added; the local host build was green throughout.
    #
    # Divergence is allowed only where it is deliberate, and the reason belongs
    # here rather than in someone's memory.
    host_only = {
        "cli.cpp",  # xllama-cli argument parsing; the app has no command line
    }
    cmake_srcs = set(
        re.findall(
            r"src/bridge/([a-z_0-9]+\.cpp)", (root / "CMakeLists.txt").read_text()
        )
    )
    vcx_srcs = set(
        re.findall(
            r"src\\bridge\\([a-z_0-9]+\.cpp)",
            (root / "uwp/xllama.vcxproj").read_text(),
        )
    )
    missing_uwp = sorted(cmake_srcs - vcx_srcs - host_only)
    missing_host = sorted(vcx_srcs - cmake_srcs)
    for s in missing_uwp:
        err(
            f"src/bridge/{s} is in CMakeLists.txt but not uwp/xllama.vcxproj (link error on CI)"
        )
    for s in missing_host:
        err(
            f"src/bridge/{s} is in uwp/xllama.vcxproj but not CMakeLists.txt (untested on host)"
        )
    stale_exempt = sorted(host_only - cmake_srcs)
    for s in stale_exempt:
        err(f"host_only lists {s}, which CMakeLists.txt no longer builds")
    if not missing_uwp and not missing_host and not stale_exempt:
        good(
            f"bridge sources agree across both build systems ({len(cmake_srcs & vcx_srcs)} shared)"
        )


def check_autopilot_ops(err, good, root: Path = ROOT):
    """Autopilot ops: the validator's table and the driver's branches."""
    # An op has to exist in two places that cannot see each other: kOps in
    # autopilot.cpp, which decides what a script may say, and the dispatch chain
    # in ApRun, which decides what happens. One without the other is a real
    # failure with a confusing shape — a script that validates and then dies at
    # run time, or a documented op no script may use.
    #
    # The list is READ from the validator rather than repeated here. Hardcoding
    # it made this check a third copy, and a third copy drifts like the other
    # two: `mark` had to be added to it by hand.
    apcpp = (root / "src/bridge/autopilot.cpp").read_text(encoding="utf-8")
    table = re.search(r"kOps\s*=\s*\{(.*?)\};", apcpp, re.S)
    if not table:
        err("autopilot.cpp: kOps table not found")
    else:
        ops = set(re.findall(r'"([a-z_]+)"', table.group(1)))
        if not ops:
            err("autopilot.cpp: kOps table is empty")
        mpcpp = mainpage_sources()
        missing = [o for o in sorted(ops) if f'a.op == "{o}"' not in mpcpp]
        for o in missing:
            err(
                f"autopilot op {o} is accepted by the validator but ApRun has no branch"
            )
        # ...and the other direction: a branch for an op the validator rejects
        # is unreachable code that looks supported.
        branches = set(re.findall(r'a\.op == "([a-z_]+)"', mpcpp))
        for o in sorted(branches - ops):
            err(
                f"ApRun has a branch for '{o}', which validate_autopilot_script rejects"
            )
        if not missing and not (branches - ops):
            good(
                f"autopilot ops ({len(ops)}) — validator table and ApRun branches agree"
            )


def check_console_gates(err, good, root: Path = ROOT):
    """Console gates: what runs vs what the runbook describes."""
    # Same shape as the autopilot-ops check above, one axis over. The gates are
    # the release contract (cite N/N PASS with N = len(gates) in the script) —
    # but the runbook is the only place that says what each one ASSERTS, and it
    # had drifted to describing four of nine. A gate that fails without a written
    # contract sends the operator to read shell.
    #
    # Read from the script, not repeated here, for the same reason as kOps.
    vc = (root / "scripts/validate-console.sh").read_text(encoding="utf-8")
    gates = set(re.findall(r"^(\w+)\) run_gate ", vc, re.M))
    runbook = (root / "docs/console-validation-runbook.md").read_text(encoding="utf-8")
    # Scope the parse to the gate list itself — from the sentence that introduces
    # it to the next heading. The file has other bolded bullet lists (the
    # failure-class breakdown below it, whose leads are "autopilot" / "marker" /
    # "timeout"), and reading the whole document takes those for gate names.
    section = re.search(r"hardware gates pass:\n(.*?)\n#", runbook, re.S)
    if not section:
        err(
            "console-validation-runbook.md: the sentence introducing the gate list moved"
        )
    section_text = section.group(1) if section else ""
    # `gguf` is written "GGUF chat" and `taesd` "TAESD", so match case-insensitively
    # on the bolded lead word rather than requiring the shell identifier verbatim.
    documented = {
        m.lower() for m in re.findall(r"^- \*\*([A-Za-z]+)", section_text, re.M)
    }
    if not gates:
        err("validate-console.sh: no `<name>) run_gate` arms found")
    else:
        undocumented = sorted(g for g in gates if g.lower() not in documented)
        for g in undocumented:
            err(
                f"console gate '{g}' runs but docs/console-validation-runbook.md does not describe it"
            )
        # The other direction: a gate described in the runbook that no longer
        # exists sends an operator to run something that will just print usage.
        # `api` is documented on purpose and lives in validate-api.sh.
        doc_only = sorted(
            d
            for d in documented
            if d not in {g.lower() for g in gates} and d not in {"api"}
        )
        for d in doc_only:
            err(
                f"the runbook describes a '{d}' gate that validate-console.sh does not run"
            )
        if not undocumented and not doc_only:
            good(
                f"console gates ({len(gates)}) — runbook describes every gate that runs"
            )


def check_agents_map(err, good, root: Path = ROOT):
    """Every tracked top-level directory appears in the AGENTS.md map."""
    # AGENTS.md calls itself the file-level map for agents and contributors, so a
    # directory missing from it is invisible to exactly the readers it is for.
    # `demo/` arrived with the capture pipeline and was absent from both trees.
    #
    # The exemptions are deliberate omissions, and they carry their reason here
    # rather than in someone's memory (same rule as `cli.cpp` above).
    # (`llama.cpp` needs no exemption: it is a submodule, so `git ls-files`
    # reports it as one gitlink entry with no path separator and it never reaches
    # this set. Adding it anyway is what the stale-exemption check below caught.)
    tree_exempt = {
        "vendor",  # patched-DLL overlay, owned by vendor-lifecycle-plan.md
        ".github",  # CI, described in the workflows section instead of the tree
    }
    agents = (root / "AGENTS.md").read_text(encoding="utf-8")
    r = subprocess.run(
        ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=False
    )
    top_dirs = {
        p.split("/", 1)[0] for p in r.stdout.splitlines() if "/" in p
    } - tree_exempt
    missing_dirs = sorted(d for d in top_dirs if f"{d}/" not in agents)
    for d in missing_dirs:
        err(f"tracked directory {d}/ does not appear in the AGENTS.md map")
    stale_tree_exempt = sorted(
        d
        for d in tree_exempt
        if d not in {p.split("/", 1)[0] for p in r.stdout.splitlines() if "/" in p}
    )
    for d in stale_tree_exempt:
        err(f"tree_exempt lists {d}/, which is no longer a tracked directory")
    if not missing_dirs and not stale_tree_exempt:
        good(f"AGENTS.md maps every tracked top-level directory ({len(top_dirs)})")


def check_memory_limits(err, good, root: Path = ROOT):
    """Uwp-constraints §14: memory limits equal their raw CSVs."""
    # Platform limits have one home (uwp-constraints.md); the numbers there must
    # still be the ones the probes recorded.
    uc = (root / "docs/uwp-constraints.md").read_text(encoding="utf-8")
    rc_lines = (
        (root / "bench/results/phase15-ramceil.csv")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    rc_head = rc_lines[0].split(",")
    rc_rows = [dict(zip(rc_head, r.split(","))) for r in rc_lines[1:]]
    ceil = max(int(r["committed_mb"]) for r in rc_rows)
    ag_lines = (
        (root / "bench/results/store-app-vs-game-2026-08-21.csv")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    ag_head = ag_lines[0].split(",")
    ag = {}
    for r in ag_lines[1:]:
        c = dict(zip(ag_head, r.split(",")))
        ag[c["designation"]] = (c["gpu_budget_mb"], c["ramceil_avail_phys_mb"])
    sec14 = uc[uc.find("### §14c") :]
    rows14 = {}
    for line in sec14.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) == 3 and cells[0] in ag:
            rows14[cells[0]] = tuple(c.removesuffix(" MB") for c in cells[1:])
    miss14 = [] if f"**{ceil} MB of heap committed" in uc else [f"{ceil} MB heap ceiling"]
    miss14 += [
        f"{d} {gpu}/{av} MB" for d, (gpu, av) in ag.items() if rows14.get(d) != (gpu, av)
    ]
    for w in miss14:
        err(f"uwp-constraints §14 does not state {w!r} from its CSV")
    if not miss14:
        good("uwp-constraints §14 memory limits match their CSVs")


def check_benchmark_summary(cat, err, good, root: Path = ROOT):
    """Benchmark summary."""
    r = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/generate-benchmark-summary.py"),
            "--check",
        ],
        capture_output=True,
        text=True,
        cwd=root,
    )
    if r.returncode != 0:
        err(f"generate-benchmark-summary.py --check failed: {r.stderr or r.stdout}")
    else:
        good("benchmark summary --check")

    md = (root / "docs/benchmarks.md").read_text(encoding="utf-8")
    block_m = re.search(
        r"BEGIN GENERATED MODEL SUMMARY -->(.*?)END GENERATED", md, re.S
    )
    if not block_m:
        err("missing GENERATED MODEL SUMMARY in benchmarks.md")
    else:
        # Perf figures outside the generated block. benchmarks.md owns the
        # numbers; a few docs keep a headline copy next to a catalogue id. Any
        # "N tok/s" (and the "N MiB" peak beside it) on a line that names a
        # catalogue id in backticks must equal a figure in the generated row for
        # that id: decode or prefill to one decimal, peak RAM exactly. A table
        # row or paragraph that carries a YYYY-MM-DD date is dated history and
        # is skipped; LAN end-to-end figures are a different measure. The rows
        # come from the same resolver the generator uses, so a remeasure that
        # moves a row makes every stale copy fail here instead of a hand-kept
        # list of headline numbers.
        import importlib.util

        gen_spec = importlib.util.spec_from_file_location(
            "generate_benchmark_summary",
            root / "scripts/generate-benchmark-summary.py",
        )
        gen_mod = importlib.util.module_from_spec(gen_spec)
        gen_spec.loader.exec_module(gen_mod)
        policy = json.loads(
            (root / "bench/benchmark-summary.json").read_text(encoding="utf-8")
        )
        figs: dict[str, tuple[set[float], set[int]]] = {}
        labels: dict[str, set[str]] = defaultdict(set)
        for row in gen_mod.resolve_rows(policy):
            model_id = row["selector"]["model"]
            tok, mib = figs.setdefault(model_id, (set(), set()))
            tok.add(round(row["decode"], 1))
            if row["prefill"] is not None:
                tok.add(round(row["prefill"], 1))
            mib.add(int(row["ram"]))
            labels[model_id].add(row["label"].split(" (")[0])
        # Every Markdown file except the owner and the records of a date:
        # campaign and phase documents, evidence, audits, plans, release notes,
        # the frozen report and the paper. A hand-kept list of six files left
        # every other current document free to keep a stale copy.
        perf_records = (
            "vendor/",
            "bench/results/",
            "docs/research/evidence/",
            "docs/audit/",
            "docs/superpowers/",
            "docs/releases/",
            "docs/phase",
            "docs/technical-report.md",
            "docs/benchmarks.md",
            "paper/",
            "CHANGELOG.md",
            "changelog.d/",
        )
        perf_docs = tuple(
            rel
            for rel in tracked_files(root, "*.md", "*.markdown")
            if not rel.startswith(perf_records)
        )
        stale = 0
        checked = 0

        def text_units(text: str) -> list[tuple[int, str]]:
            """Table rows one by one; prose as whole paragraphs or list items, so
            a figure and the model it belongs to may sit on different lines."""
            units: list[tuple[int, str]] = []
            cur: list[str] = []
            start = 0
            for no, raw in enumerate(text.splitlines(), 1):
                s = raw.strip()
                new_item = (
                    not s
                    or s.startswith(("|", "#", "- ", "* "))
                    or re.match(r"\d+\. ", s)
                )
                if new_item and cur:
                    units.append((start, " ".join(cur)))
                    cur = []
                if s.startswith("|"):
                    units.append((no, s))
                elif s:
                    if not cur:
                        start = no
                    cur.append(s)
            if cur:
                units.append((start, " ".join(cur)))
            return units

        for rel in perf_docs:
            for no, line in text_units((root / rel).read_text(encoding="utf-8")):
                # LAN end-to-end figures are a different measure; the Series X
                # check below ties them to their CSV.
                if "end to end" in line or "end-to-end" in line:
                    continue
                # A unit that carries its own date is history ("then 97.9 on
                # 2026-11-15"), not a claim about the current row.
                if re.search(r"\b20\d\d-\d\d-\d\d\b", line):
                    continue
                # So is one tied to a past release ("v0.3.1: 71.7 tok/s").
                if re.search(r"(?<![\w.])v\d+\.\d+\.\d+\b", line):
                    continue
                ids = [
                    n
                    for n in figs
                    if n in cat
                    and (
                        f"`{n}`" in line
                        or any(
                            re.search(rf"(?<![\w.-]){re.escape(lab)}(?![\w.-])", line)
                            for lab in labels[n]
                        )
                    )
                ]
                toks = {
                    round(float(x), 1)
                    for x in re.findall(r"(\d+(?:\.\d+)?)\*{0,2}\s*tok/s", line)
                }
                if not ids or not toks:
                    continue
                # Deltas ("+1437 MiB") are differences, not peaks.
                mibs = {
                    int(x) for x in re.findall(r"(?<![+−\-\d])(\d+)\s*MiB", line)
                }
                want_tok = set().union(*(figs[n][0] for n in ids))
                want_mib = set().union(*(figs[n][1] for n in ids))
                checked += 1
                bad_tok = sorted(toks - want_tok)
                bad_mib = sorted(mibs - want_mib)
                if bad_tok or bad_mib:
                    stale += 1
                    err(
                        f"{rel}:{no}: {', '.join(ids)} figure(s) "
                        f"{bad_tok + bad_mib} not in the generated benchmarks.md row"
                    )
        if not stale:
            good(f"perf figures next to catalogue ids match the summary ({checked} lines)")

        # The Series X LAN end-to-end figures (measured by Joshua Henne (Eidon Labs Inc.), xllama contributor) are not in the
        # generated summary; README and positioning quote them, so derive them
        # from the raw CSV they come from and require each doc to say exactly that.
        sx_path = root / "bench/results/series-x-end-to-end-2026-11-13.csv"
        sx: dict[tuple[str, str], list[float]] = defaultdict(list)
        sx_lines = sx_path.read_text(encoding="utf-8").strip().splitlines()
        sx_head = sx_lines[0].split(",")
        for line in sx_lines[1:]:
            c = dict(zip(sx_head, line.split(",")))
            sx[(c["designation"], c["batch"])].append(float(c["end_to_end_tok_s"]))

        def sx_mean(key: tuple[str, str]) -> str:
            return f"{sum(sx[key]) / len(sx[key]):.1f}"

        pre = [sum(v) / len(v) for k, v in sx.items() if k[0] == "pre-game"]
        sx_want = {
            "README.md": (
                f"**{sx_mean(('post-game', 'heavy-2'))} tok/s**",
                f"{min(pre):.1f} to {max(pre):.1f} tok/s",
                f"**{sx_mean(('post-game', 'atlas-1.2b-cpu'))} tok/s**",
                "series-x-end-to-end-2026-11-13.csv",
            ),
            "docs/positioning.md": (
                f"{sx_mean(('post-game', 'heavy-2'))} tok/s",
                f"{min(pre):.1f} to {max(pre):.1f} tok/s",
                "series-x-end-to-end-2026-11-13.csv",
            ),
        }
        sx_bad = 0
        for rel, wants in sx_want.items():
            text = (root / rel).read_text(encoding="utf-8")
            for want in wants:
                if want not in text:
                    sx_bad += 1
                    err(f"{rel}: Series X LAN figure {want!r} (from {sx_path.name}) missing")
        if not sx_bad:
            good(f"Series X LAN figures match {sx_path.name}")

        # benchmarks.md prose outside the generated blocks is history: it may
        # quote a number with its date and package, but it may not call a number
        # "current" — the generated table is the only current figure.
        prose = re.sub(
            r"<!-- BEGIN GENERATED (.*?)-->.*?<!-- END GENERATED \1-->",
            "",
            md,
            flags=re.S,
        )
        current = [
            line.strip()
            for line in prose.splitlines()
            if re.search(r"\bcurrent(ly)?\b", line, re.I)
            and re.search(r"\d+\.\d+", line)
        ]
        for line in current:
            err(f"benchmarks.md prose calls a number current: {line[:90]}")
        if not current:
            good("benchmarks.md prose quotes numbers as dated history only")

        # The README "Models and performance" figures are generated by
        # scripts/generate-readme-charts.py from the same rows as the summary
        # (resolve_rows), and its --check step in CI fails on any drift. Here,
        # only require that the section carries the generated block and no
        # hand-written figure table beside it.
        readme = (root / "README.md").read_text(encoding="utf-8")
        sec = re.search(r"## Models and performance.*?(?=\n## )", readme, re.S)
        if not sec:
            err("README Models and performance section not found")
        else:
            body = re.sub(
                r"<!-- BEGIN GENERATED README MATRIX -->.*?<!-- END GENERATED README MATRIX -->",
                "",
                sec.group(0),
                flags=re.S,
            )
            if "<!-- BEGIN GENERATED README MATRIX -->" not in sec.group(0):
                err("README Models and performance has no generated matrix "
                    "(scripts/generate-readme-charts.py)")
            elif re.search(r"^\|.*\d+\.\d", body, re.M):
                err("README Models and performance has a hand-written figure table; "
                    "the generated matrix is the only one")
            else:
                good("README model matrix is the generated block")


STORE_MODEL_ID_RE = re.compile(r"`([a-z][a-z0-9.]*(?:-[a-z0-9.]+)+)`")
STORE_YES_MARKS = frozenset({"yes", "true", "y", "store"})


def manifest_store_ids(cat: dict) -> set[str]:
    """Catalogue ids with `store: true` (the Store edition allowlist)."""
    return {n for n, e in cat.items() if e.get("store")}


def _md_table_cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _md_header_names(cells: list[str]) -> list[str]:
    return [re.sub(r"\*", "", c).strip() for c in cells]


def matrix_store_ids(text: str) -> tuple[set[str] | None, list[str]]:
    """Catalogue ids whose Store cell is a yes-mark.

    A Store-yes row must contribute a hyphenated catalogue id or it is an
    error that names the row (empty cell, `—`, or a backticked token with
    no hyphen). None for the set if no Store column exists.
    """
    found: set[str] = set()
    problems: list[str] = []
    saw_column = False
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("|"):
            names = _md_header_names(_md_table_cells(line))
            if "Store" in names and "Catalogue" in names:
                saw_column = True
                store_i = names.index("Store")
                cat_i = names.index("Catalogue")
                model_i = names.index("Model") if "Model" in names else None
                i += 1
                if i < len(lines) and set(lines[i].strip()) <= set("|:- "):
                    i += 1
                while i < len(lines) and lines[i].startswith("|"):
                    row = _md_table_cells(lines[i])
                    if len(row) > max(store_i, cat_i):
                        mark = re.sub(r"[*_`]", "", row[store_i]).strip().casefold()
                        if mark in STORE_YES_MARKS:
                            cell = row[cat_i]
                            ids = STORE_MODEL_ID_RE.findall(cell)
                            if ids:
                                found.update(ids)
                            else:
                                named = (
                                    model_i is not None
                                    and model_i < len(row)
                                    and row[model_i].strip()
                                )
                                label = row[model_i].strip() if named else "(unnamed)"
                                got = cell.strip() or "(empty)"
                                problems.append(
                                    f"docs/model-matrix.md Store yes row {label}: "
                                    f"Catalogue cell has no catalogue id (got {got})"
                                )
                    i += 1
                continue
        i += 1
    return (found if saw_column else None), problems


def editions_store_ids(text: str) -> set[str] | None:
    """Catalogue ids in the editions.md Catalogue / Store `only:` list.

    The filter explanation after that list (kinds such as `ort-genai`) is
    not part of the list. Unknown ids in the list are kept, so a made-up
    extra cannot pass by being absent from the catalogue. None if the
    Catalogue row is missing.
    """
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = _md_table_cells(line)
        if cells and cells[0].casefold() == "catalogue" and len(cells) >= 2:
            cell = cells[1]
            m = re.search(r'"store"\s*:\s*true`[^.\n]*only:\s*', cell, re.I)
            if m:
                rest = re.split(r"\s*\(\[|\.\s+", cell[m.end():], maxsplit=1)[0]
                return set(STORE_MODEL_ID_RE.findall(rest))
            return set(STORE_MODEL_ID_RE.findall(cell))
    return None


def _store_set_errors(where: str, got: set[str], want: set[str]) -> list[str]:
    msgs = []
    extra = sorted(got - want)
    missing = sorted(want - got)
    if extra:
        msgs.append(
            f"{where} extra Store model(s): {', '.join(extra)} "
            "(not store: true in uwp/models/manifest.json)"
        )
    if missing:
        msgs.append(
            f"{where} missing Store model(s): {', '.join(missing)} "
            "(store: true in uwp/models/manifest.json)"
        )
    return msgs


def check_store_edition_facts(cat, err, good, root: Path = ROOT) -> None:
    """Store-edition facts in docs must copy the manifest `store: true` set,
    and README.md must not call any model a default (v1.13 has none;
    LFM2.5-350M is recommended)."""
    want = manifest_store_ids(cat)
    want_list = ", ".join(sorted(want)) if want else "(none)"

    mm_text = (root / "docs/model-matrix.md").read_text(encoding="utf-8")
    got_mm, row_errs = matrix_store_ids(mm_text)
    for msg in row_errs:
        err(msg)
    if got_mm is None:
        err(
            "docs/model-matrix.md has no Store column; expected store: true "
            f"models: {want_list}"
        )
    else:
        mm_errs = _store_set_errors("docs/model-matrix.md Store column", got_mm, want)
        for msg in mm_errs:
            err(msg)
        if not mm_errs and not row_errs:
            good(
                f"model-matrix Store column matches manifest store: true "
                f"({len(want)} models)"
            )

    ed_text = (root / "docs/editions.md").read_text(encoding="utf-8")
    got_ed = editions_store_ids(ed_text)
    if got_ed is None:
        err(
            "docs/editions.md has no Catalogue row listing Store models; "
            f"expected store: true models: {want_list}"
        )
    else:
        ed_errs = _store_set_errors("docs/editions.md Store catalogue", got_ed, want)
        for msg in ed_errs:
            err(msg)
        if not ed_errs:
            good(
                f"editions.md Store catalogue matches manifest store: true "
                f"({len(want)} models)"
            )

    readme = (root / "README.md").read_text(encoding="utf-8")
    if re.search(r"default\s+model", readme, re.I):
        err(
            'README.md says "default model"; v1.13 has no default model '
            "(LFM2.5-350M is recommended)"
        )
    else:
        good("README.md does not call any model a default")


def check_model_matrix(err, good, root: Path = ROOT):
    """Model-matrix keeps status, not a second perf table."""
    # docs/benchmarks.md is the numbers SSOT and model-matrix.md is the status
    # SSOT. The inventory tables used to restate prefill/decode/peak and drifted
    # from the generated rows; they now carry no perf columns, and a column that
    # comes back fails here.
    mm_path = root / "docs/model-matrix.md"
    perf_cols = {"Prefill", "Decode", "Decode spread", "Peak MiB"}
    perf_headers = []
    for line in mm_path.read_text(encoding="utf-8").splitlines():
        cells = {c.strip() for c in line.strip().strip("|").split("|")}
        if line.startswith("|") and "Catalogue" in cells and cells & perf_cols:
            perf_headers.append(", ".join(sorted(cells & perf_cols)))
    for cols in perf_headers:
        err(f"model-matrix inventory table has perf column(s) {cols}; link benchmarks.md")
    if not perf_headers:
        good("model-matrix inventory tables carry no perf columns")
    return mm_path


def check_models_documented(cat, bench_only_models, mm_path, err, good, root: Path = ROOT):
    """Every catalogue model is documented, and no doc invents one."""
    # model-matrix.md is the status SSOT, and it grew one table per campaign (A1
    # with Role/n_ctx/Template, A2 with Status). A reader has to union them, and a
    # new catalogue entry can simply be missing — which is how the phase14 models
    # would have shipped undocumented. Coverage in both directions, plus the two
    # policy fields that change behaviour (role, n_ctx).
    if mm_path.exists():
        mm_text = mm_path.read_text(encoding="utf-8")
        text_models = {n: e for n, e in cat.items() if e.get("kind") != "diffusion"}
        # Rows mentioning each id, so the field checks look only where the id is.
        rows_for: dict[str, list[str]] = {n: [] for n in text_models}
        for line in mm_text.splitlines():
            if not line.startswith("|"):
                continue
            for n in text_models:
                if f"`{n}`" in line:
                    rows_for[n].append(line)

        undocumented = sorted(n for n, r in rows_for.items() if not r)
        if undocumented:
            err(
                "model-matrix: catalogue models absent from the inventory: "
                + ", ".join(undocumented)
            )
        else:
            good(f"model-matrix documents all {len(text_models)} catalogue text models")

        # The reverse direction: every OTHER backticked token in the inventory is
        # either a documented status label or a pointer to evidence — and a pointer
        # that no longer resolves is drift with a straight face. (An earlier
        # version of this check just warned about "unknown ids" and flagged twelve
        # legitimate ones; a check that cries wolf gets ignored.)
        status_vocab = (
            set(
                re.findall(
                    r"`([a-z-]+)`", re.search(r"\*\*Status\*\*.*", mm_text).group(0)
                )
            )
            if re.search(r"\*\*Status\*\*.*", mm_text)
            else set()
        )
        claimed = set(re.findall(r"`([a-z][a-z0-9.]*(?:-[a-z0-9.]+)+)`", mm_text))
        dangling, evidence_ok = [], 0
        for tok in sorted(claimed - set(cat) - status_vocab - bench_only_models):
            if tok.endswith(
                (".md", ".csv", ".json", ".jsonl", ".txt", ".py", ".sh", ".h", ".cpp")
            ):
                continue
            if "_" in tok:  # code identifiers (strip_thinking_content, ...)
                continue
            if (root / f"bench/results/{tok}.csv").exists() or (
                root / f"bench/prompts/{tok}.txt"
            ).exists():
                evidence_ok += 1
                continue
            dangling.append(tok)
        if dangling:
            err(
                "model-matrix: backticked tokens that are neither a catalogue id, a "
                "status label, nor resolvable evidence: " + ", ".join(dangling)
            )
        else:
            good(f"model-matrix evidence pointers resolve ({evidence_ok} files)")

        for n, e in text_models.items():
            rows = " ".join(rows_for.get(n, []))
            if not rows:
                continue
            if e.get("role") == "coding" and "coding" not in rows:
                err(
                    f"model-matrix {n}: catalogue role is coding, the row does not say so"
                )
            want_ctx = e.get("n_ctx") or 0
            if want_ctx and str(want_ctx) not in rows:
                err(
                    f"model-matrix {n}: catalogue n_ctx {want_ctx} missing from the row"
                )


def check_stale_sizes(sizes, err, good, root: Path = ROOT):
    """Stale size patterns (live docs only)."""
    skip = {
        "docs/technical-report.md",
        "docs/benchmarks.md",
        "docs/phase7-hypotheses.md",
        "CHANGELOG.md",
    }
    stale = [
        (r"697 MB", "LFM1.2 size understated"),
        (r"1\.46 GB", "LFM2.6 size understated"),
    ]
    for path in list(root.glob("*.md")) + list((root / "docs").glob("*.md")):
        rel = path.relative_to(root).as_posix()
        if rel in skip:
            continue
        text = path.read_text(encoding="utf-8")
        for pat, msg in stale:
            if re.search(pat, text):
                err(f"{rel}: stale {msg}")

    # corrected sizes present
    for path, needles in [
        (
            "docs/model-selection.md",
            ["~219 MB", "~696 MB", "~1.56 GB", "~533 MB", "~421 MB"],
        ),
        ("docs/using-the-app.md", ["~219 MB"]),
        ("README.md", ["~219 MB"]),
    ]:
        text = (root / path).read_text(encoding="utf-8")
        for n in needles:
            if n not in text:
                err(f"{path} missing {n}")
    good("catalogue size headlines match manifest (±1 MB rounding)")

    # size vs manifest numerical closeness for LFM/Qwen
    for name, claimed_mb in [
        ("lfm25-350m", 219),
        ("lfm25-1.2b-instruct", 696),
        ("qwen35-0.8b", 533),
        ("smollm2-360m-cpu-int4", 421),
    ]:
        actual = sizes[name] / 1e6
        if abs(actual - claimed_mb) > 1.0:
            err(f"manifest {name}={actual:.1f} MB vs claimed ~{claimed_mb}")


def check_evidence_files(err, good, root: Path = ROOT):
    """Evidence files."""
    p10 = json.loads(
        (root / "bench/results/phase10-console-devtrain-result.json").read_text(
            encoding="utf-8"
        )
    )
    if not p10.get("success") or p10.get("peak_ws_mb") != 1195:
        err(f"phase10 evidence unexpected: {p10}")
    else:
        good("phase10 peak_ws_mb=1195 success")

    h9: dict[str, list[bool]] = defaultdict(list)
    # 2026-09-30 (#243): the canonical H9 source is the full re-run with the
    # corrected grounded_qa scorer; phase7-h9.jsonl stays as raw history.
    with (root / "bench/results/2026-09-30-h9-rescore.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            h9[row["model"]].append(bool(row["pass"]))
    expect_h9 = {
        "lfm25-1.2b-instruct": (6, 8),
        "lfm2-2.6b": (7, 8),
        "lfm25-350m": (4, 8),
        "llama32-3b": (5, 8),
        "gemma4-e2b": (6, 8),
        # Phase 16 (2026-08-10): measured into bench/results/phase7-h9.jsonl,
        # which is the canonical combined source this check reads.
        "lfm25-230m": (1, 8),
        "lfm25-230m-qad": (1, 8),
        "gemma3-270m": (3, 8),
        # 2026-09-30 catalogue gates (#268): phi4-mini T3 H9.
        "phi4-mini": (6, 8),
        # 2026-12-01 (#521): granite42-3b, which replaced phi4-mini, on v0.8.0.
        "granite42-3b": (6, 8),
    }
    for model, (a, b) in expect_h9.items():
        s, n = sum(h9[model]), len(h9[model])
        if (s, n) != (a, b):
            err(f"H9 {model}={s}/{n} expected {a}/{b}")
    good("H9 scores match docs")

    # #597: standard benchmarks are informational. H9 stays the quality source
    # and the published section says so; generate-benchmark-summary.py --check
    # keeps its numbers equal to the committed results.
    summary_policy = json.loads((root / "bench/benchmark-summary.json").read_text(encoding="utf-8"))
    bench_md = (root / "docs/benchmarks.md").read_text(encoding="utf-8")
    if summary_policy["quality"]["source"] != "2026-09-30-h9-rescore.jsonl":
        err("benchmark-summary.json quality.source must stay the H9 rescore (#597)")
    elif "standard" not in summary_policy:
        err("benchmark-summary.json has no standard section (#597)")
    elif "stays the only promotion gate" not in bench_md:
        err("docs/benchmarks.md standard section must say H9 stays the only promotion gate")
    else:
        good("standard benchmarks informational, H9 stays the gate")


def check_conflict_markers(err, good, root: Path = ROOT):
    """Leftover merge conflict markers."""
    # 2026-11-16: three zdiff3 base markers ("||||||| parent of ...") reached
    # main inside CHANGELOG.md; prettier had indented them into a list item,
    # so a column-0 check would not have caught them. Indentation is allowed.
    import re as _re
    import subprocess as _sp
    marker = _re.compile(r"^\s*(<{7}|\|{7}|>{7})( |$)")
    # Every tracked file (NUL-separated, so names with spaces survive); binary
    # files are skipped by the decode, the submodule and vendored trees by path.
    tracked = _sp.run(["git", "ls-files", "-z"], cwd=root, capture_output=True,
                      check=False).stdout.decode("utf-8", "replace").split("\0")
    hits = []
    for rel in filter(None, tracked):
        if rel.startswith(("llama.cpp/", "vendor/")):
            continue
        try:
            raw = (root / rel).read_bytes()
            if b"\0" in raw:
                continue
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        hits += [f"{rel}:{n}" for n, line in enumerate(text.splitlines(), 1) if marker.match(line)]
    if hits:
        err(f"merge conflict markers left in tracked files: {hits[:10]}")
    else:
        good("no merge conflict markers in tracked files")


def check_links(err, good, root: Path = ROOT):
    """Links."""
    def check_links(md: Path, base: Path) -> list[str]:
        broken: list[str] = []
        # Fenced blocks and inline code spans hold C++ snippets whose lambdas
        # (`[](std::string_view m){...}`) parse as markdown links — strip them
        # before matching.
        text = md.read_text(encoding="utf-8")
        text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        text = re.sub(r"`[^`\n]*`", "", text)
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if link.startswith(("http", "#", "mailto:")):
                continue
            target = link.split("#")[0]
            if not target:
                continue
            p = base / target
            if not p.exists() and not (root / target).exists():
                broken.append(link)
        return broken

    # Every Markdown file we own, not a hand-picked three: model-matrix.md is the
    # status SSOT and is dense with relative links, and it was unguarded — a
    # dangling link there survived a full green run.
    # Ask git what we own instead of globbing the disk. Globbing scanned a
    # contributor's `scripts/lora-spike/.venv/` and generated `training/out/`
    # adapters — files CI never checks out, so the check passed there and could
    # fail only locally, which makes the pre-push run untrustworthy. `git
    # ls-files` also drops the llama.cpp submodule for free (one gitlink entry,
    # no path separator), the same reason the AGENTS tree check above uses it.
    md_exempt = ("vendor/",)  # vendored READMEs, owned by vendor-lifecycle-plan.md
    r = subprocess.run(
        ["git", "ls-files", "*.md", "*.markdown"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    md_files = sorted(
        root / rel
        for rel in r.stdout.splitlines()
        if rel and not rel.startswith(md_exempt)
    )
    if not md_files:
        err("no tracked Markdown files found — is this a git checkout?")
    link_errors = 0
    for path in md_files:
        broken = check_links(path, path.parent)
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
    docs_md = {
        p for p in md_files if p.is_relative_to(root / "docs")
    }

    def doc_targets(md: Path) -> list[Path]:
        text = md.read_text(encoding="utf-8")
        text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        out: list[Path] = []
        for link in re.findall(r"\]\(([^)\s]+)\)", text):
            if link.startswith(("http", "#", "mailto:")):
                continue
            tgt = (md.parent / link.split("#")[0]).resolve()
            if tgt.is_dir():
                readme = tgt / "README.md"
                if readme.exists():
                    out.append(readme)
                else:
                    out += sorted(tgt.glob("*.md"))
                    out += sorted(tgt.glob("*/README.md"))
            elif tgt.suffix in (".md", ".markdown"):
                out.append(tgt)
        return out

    reached: set[Path] = set()
    todo = [root / "docs/README.md"]
    while todo:
        cur = todo.pop()
        if cur in reached or not cur.exists():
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


def check_health_patches(err, good, root: Path = ROOT):
    """Api-endpoint /health example lists exactly the applied llama patches."""
    # tests/test_llama_patches.cpp ties kLlamaPatches to patches/0*.patch; the
    # documented example follows the same truth.
    want_patches = sorted(p.stem for p in (root / "patches").glob("0*.patch"))
    api_doc = (root / "docs/api-endpoint.md").read_text(encoding="utf-8")
    health = re.search(r'"patches":\s*\[(.*?)\]', api_doc, re.S)
    doc_patches = re.findall(r'"([^"]+)"', health.group(1)) if health else []
    if doc_patches != want_patches:
        err(
            f"api-endpoint.md /health patches {doc_patches} != patches/0*.patch "
            f"{want_patches}"
        )
    else:
        good(f"api-endpoint /health example lists the {len(want_patches)} llama patches")


def check_ci_gates(err, warn, good, root: Path = ROOT):
    """CI gates."""
    wf = (root / ".github/workflows/build-linux.yml").read_text(encoding="utf-8")
    if "clang-format" not in wf:
        warn("build-linux.yml missing clang-format")
    if "generate-benchmark-summary.py --check" not in wf:
        err("build-linux.yml must run generate-benchmark-summary.py --check")
    else:
        good("CI enforces benchmark summary")

    check_wdp_base_url(err, good)
    check_tool_pins(err, good)
    check_shader_headers(err, good)
    check_test_temp_paths(err, good)
    check_changelog_fragments(err, good)
    check_hardware_peaks(err, good)
    check_evidence_self_contained(err, good)
    check_log_greps(err, good)
    check_sdk_reference(err, good)
    check_capability_matrix(err, good)
    check_upstream_table(err, good)
    check_build_preset_jobs(err, good)
    check_python_tests_in_ci(err, good)
    check_doc_anchors(err, good)
    check_evidence_layout(err, good)
    check_weight_pins(err, warn, good)


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []
    ok: list[str] = []

    def err(msg: str) -> None:
        errors.append(msg)

    def warn(msg: str) -> None:
        warnings.append(msg)

    def good(msg: str) -> None:
        ok.append(msg)

    cat, sizes, license_dir, bench_only_models = check_catalogue(err, good)
    mh = check_code_defaults(cat, license_dir, err, good)
    check_nuget_pins(err, good)
    check_package_identity(err, good)
    check_version(err, warn, good)
    check_build_wiring(err, good)
    api_doc = check_api_routes(err, good)
    check_lan_api_defaults(api_doc, err, good)
    check_personalize(err, good)
    check_sampling_shared(mh, err, good)
    check_pillars_separate(err, good)
    check_doc_script_references(err, good)
    check_training_jobs(err, warn, good)
    check_bridge_sources(err, good)
    check_autopilot_ops(err, good)
    check_console_gates(err, good)
    check_agents_map(err, good)
    check_memory_limits(err, good)
    check_benchmark_summary(cat, err, good)
    mm_path = check_model_matrix(err, good)
    check_models_documented(cat, bench_only_models, mm_path, err, good)
    check_store_edition_facts(cat, err, good)
    check_stale_sizes(sizes, err, good)
    check_evidence_files(err, good)
    check_conflict_markers(err, good)
    md_files = check_links(err, good)
    check_docs_reachable(md_files, err, good)
    check_docs_index(err, good)
    check_health_patches(err, good)
    check_ci_gates(err, warn, good)
    check_vendored_sources(err, good)

    # --- report ---
    print("=" * 60)
    print(f"OK {len(ok)}  WARN {len(warnings)}  ERR {len(errors)}")
    print("=" * 60)
    for msg in ok:
        print("  ✓", msg)
    for msg in warnings:
        print("  !", msg)
    for msg in errors:
        print("  ✗", msg)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
