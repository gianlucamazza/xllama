#!/usr/bin/env python3
"""README benchmark charts and model matrix for xllama.

Reads only committed repository files:
  bench/benchmark-summary.json   (row selection policy, no metric values; its
                                  "readme" block names the context sweeps and
                                  the latest release tag)
  bench/results/**               (the CSVs the policy selects, and the
                                  context-sweep campaigns' cells.csv)
  uwp/models/manifest.json       (catalogue: names, files, sizes, n_ctx, roles)
  include/xllama/inference_params.h (kDefaultNCtx, the app default context)

Writes:
  docs/media/bench-decode.svg
  docs/media/bench-speed-memory.svg
  docs/media/bench-memory-context.svg
  README.md          between <!-- BEGIN/END GENERATED README MATRIX -->
  docs/benchmarks.md between <!-- BEGIN/END GENERATED FULL MODEL MATRIX -->

Rules enforced here:
  * rows come from scripts/generate-benchmark-summary.py's resolve_rows, so
    the medians and spreads are the ones docs/benchmarks.md prints; nothing
    is interpolated or estimated;
  * a missing value prints "not measured";
  * any row or campaign whose source path or host tag names Series X is
    refused and listed on stderr (Series S figures only);
  * deterministic SVG output (fixed hashsalt, no date metadata), so CI can
    regenerate and fail on any byte difference (--check).

Usage: python3 scripts/generate-readme-charts.py [--check]
"""
from __future__ import annotations

import argparse
import csv
import difflib
import importlib.util
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

# Light-theme colours double as CSS hooks: the injected <style> swaps them
# under prefers-color-scheme: dark (GitHub renders README SVGs as <img>, where
# the media query follows the viewer's theme).
FG = "#1f2328"      # text
MUTED = "#59636e"   # secondary text
GRID = "#d1d9e0"    # grid / spines
DARK_CSS = (
    "<style>@media (prefers-color-scheme: dark){"
    f'[style*="fill: {FG}"]{{fill:#e6edf3 !important}}'
    f'[style*="stroke: {FG}"]{{stroke:#e6edf3 !important}}'
    f'[style*="fill: {MUTED}"]{{fill:#9198a1 !important}}'
    f'[style*="stroke: {MUTED}"]{{stroke:#9198a1 !important}}'
    f'[style*="stroke: {GRID}"]{{stroke:#3d444d !important}}'
    "}</style>"
)
# Backend series colours, readable on white and on #0d1117.
BACKEND_COLOUR = {"llama": "#3b82f6", "d3d12": "#f59e0b", "ort": "#10b981", "dml": "#a855f7"}
BACKEND_NAME = {
    "llama": "llama.cpp CPU",
    "d3d12": "llama.cpp d3d12 GPU",
    "ort": "ONNX CPU",
    "dml": "ONNX DirectML GPU",
}
NOT_MEASURED = "not measured"
CLAIM = "not a speed claim beyond these runs"

ROOT = Path(__file__).resolve().parents[1]
README_MARKER = "README MATRIX"
FULL_MARKER = "FULL MODEL MATRIX"
SVG_OUTPUTS = (
    "docs/media/bench-decode.svg",
    "docs/media/bench-speed-memory.svg",
    "docs/media/bench-memory-context.svg",
)
# Tool-call evidence committed on Series S: catalogue id -> result directory.
# Only presence of an on-device tool-call probe is reported, not a score
# (the eval suite is a third party's and its case sets differ per model).
TOOL_EVIDENCE = {
    "lfm25-1.2b-instruct": "2026-11-27-lfm2-tool-parser-backports",
    "lfm25-8b-a1b": "2026-11-27-lfm2-tool-parser-backports",
}
HELD_MARKERS = ("series-x", "seriesx", "series_x")


def load_generator(repo: Path):
    sys.path.insert(0, str(repo / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "gen_summary", repo / "scripts" / "generate-benchmark-summary.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def is_held(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in HELD_MARKERS)


def build_from_note(note: str) -> str | None:
    m = re.search(r"(?<![\d.])(\d+\.\d+\.\d+\.\d{3,4})(?![\d.])", note or "")
    return m.group(1) if m else None


def console_from_hosts(hosts: set[str]) -> str:
    tags = sorted(hosts)
    if all(t.startswith("xbox-series-s") for t in tags):
        return "Xbox Series S"
    return "host tag " + ", ".join(tags)


def setup_style():
    plt.rcParams.update(
        {
            "svg.fonttype": "none",  # real <text>, system sans-serif, no embedded/external fonts
            "svg.hashsalt": "xllama-readme-charts",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
            "font.size": 10,
            "text.color": FG,
            "axes.labelcolor": FG,
            "axes.edgecolor": GRID,
            "xtick.color": FG,
            "ytick.color": FG,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "savefig.facecolor": "none",
            "savefig.transparent": True,
        }
    )


def finish_svg(fig, title: str, desc: str) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", metadata={"Date": None, "Creator": None})
    plt.close(fig)
    svg = buf.getvalue()
    esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    svg = re.sub(
        r"(<svg[^>]*>)",
        lambda m: m.group(1)
        + f"\n <title>{esc(title)}</title>\n <desc>{esc(desc)}</desc>\n {DARK_CSS}",
        svg,
        count=1,
    )
    svg = re.sub(r"<metadata>.*?</metadata>\n?", "", svg, flags=re.S)
    return svg


# Matplotlib writes SVG coordinates with six decimals. A layout value that sits
# exactly on a rounding tie (20.7984375) can come out as ...437 on one run and
# ...438 on another, from float error far below anything visible (#1258). Two
# SVGs that differ only there are the same chart: every token outside numbers
# must match, and every number within SVG_TOLERANCE.
SVG_TOLERANCE = 1e-5
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?")


def same_output(rel: str, on_disk: str, text: str) -> bool:
    if on_disk == text:
        return True
    if not rel.endswith(".svg"):
        return False
    a, b = _NUMBER.split(on_disk), _NUMBER.split(text)
    na, nb = _NUMBER.findall(on_disk), _NUMBER.findall(text)
    if a != b or len(na) != len(nb):
        return False
    return all(x == y or abs(float(x) - float(y)) <= SVG_TOLERANCE for x, y in zip(na, nb))


def footer(fig, lines: list[str]):
    fig.text(0.0, -0.02, "\n".join(lines), ha="left", va="top", fontsize=7.5, color=MUTED, wrap=True)


# ---------------------------------------------------------------- data

def summary_rows(gen, repo: Path):
    policy = json.loads((repo / "bench/benchmark-summary.json").read_text(encoding="utf-8"))
    catalogue = json.loads((repo / "uwp/models/manifest.json").read_text(encoding="utf-8"))
    rows = gen.resolve_rows(policy, catalogue)
    kept, held = [], []
    for r in rows:
        if is_held(r["source"]) or any(is_held(h) for h in r["hosts"]):
            held.append(r)
            continue
        if not r.get("catalogue_entry"):
            continue  # README shows catalogue models only; docs/benchmarks.md keeps the rest
        kept.append(r)
    return kept, held, catalogue


def readme_policy(repo: Path) -> dict:
    policy = json.loads((repo / "bench/benchmark-summary.json").read_text(encoding="utf-8"))
    return policy.get("readme", {})


def context_sweeps(repo: Path, campaigns: list[str]):
    """Cells of the context-sweep campaigns. Build and console come from each
    campaign's run notes; a campaign that does not state them is an error."""
    out = []
    for camp in campaigns:
        d = repo / "bench/results" / camp
        notes = (d / "README.md").read_text(encoding="utf-8")
        build = re.search(r"\*\*(\d+\.\d+\.\d+\.\d+)\*\*", notes)
        console = re.search(r"Series S \(`([^`]+)`", notes)
        if not build or not console:
            raise ValueError(f"{camp}: build or console not stated in README.md")
        if is_held(console.group(1)) or is_held(camp):
            print(f"held (Series X): bench/results/{camp}", file=sys.stderr)
            continue
        limit = re.search(r"over the (\d+) MB app limit", notes)
        with (d / "cells.csv").open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if is_held(row.get("cell", "")) or is_held(row.get("detail", "")):
                    continue
                out.append(
                    {
                        **row,
                        "campaign": camp,
                        "build": build.group(1),
                        "console_tag": console.group(1),
                        "app_limit_mb": int(limit.group(1)) if limit else None,
                    }
                )
    return out


def default_n_ctx(repo: Path) -> int:
    m = re.search(r"kDefaultNCtx\s*=\s*(\d+)", (repo / "include/xllama/inference_params.h").read_text(encoding="utf-8"))
    if not m:
        raise ValueError("kDefaultNCtx not found")
    return int(m.group(1))


def release_names(repo: Path, ref: str | None) -> set[str] | None:
    if not ref:
        return None
    try:
        txt = subprocess.run(
            ["git", "-C", str(repo), "show", f"{ref}:uwp/models/manifest.json"],
            check=True, capture_output=True, text=True,
        ).stdout
    except subprocess.CalledProcessError:
        raise SystemExit(f"release ref {ref} not available (fetch tags first)")
    return {e["name"] for e in json.loads(txt)["models"]}


# ---------------------------------------------------------------- charts

def short_label(r) -> str:
    label = re.sub(r"\s*\(.*\)$", "", r["label"])
    gpu = " · GPU" if r["backend_key"] in ("d3d12", "dml") else ""
    return f"{label} · {r['quant']}{gpu}"


def chart_decode(rows) -> str:
    rows = sorted(rows, key=lambda r: r["decode"])
    fig, (ax_d, ax_p) = plt.subplots(
        1, 2, figsize=(9.6, 0.34 * len(rows) + 1.6), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    y = range(len(rows))
    labels = [short_label(r) for r in rows]
    for ax, key, title in ((ax_d, "decode", "Decode tok/s (median)"), (ax_p, "prefill", "Prefill tok/s (median)")):
        for i, r in zip(y, rows):
            v = r[key]
            colour = BACKEND_COLOUR[r["backend_key"]]
            if v is None:
                ax.text(0, i, " " + NOT_MEASURED, va="center", fontsize=8, color=MUTED)
                continue
            ax.barh(i, v, color=colour, height=0.66)
            if key == "decode" and r.get("spread"):
                lo, hi, _ = r["spread"]
                ax.plot([lo, hi], [i, i], color=FG, linewidth=1.1)
            end = max(v, r["spread"][1]) if key == "decode" and r.get("spread") else v
            ax.text(end, i, f" {v:.1f}", va="center", fontsize=8, color=FG)
        ax.set_title(title, fontsize=10, color=FG, loc="left")
        ax.grid(axis="y", visible=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.margins(x=0.18)
    ax_d.set_yticks(list(y), labels, fontsize=8.5)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=BACKEND_COLOUR[k]) for k in BACKEND_COLOUR if any(r["backend_key"] == k for r in rows)
    ]
    names = [BACKEND_NAME[k] for k in BACKEND_COLOUR if any(r["backend_key"] == k for r in rows)]
    ax_p.legend(handles, names, loc="lower right", fontsize=8, frameon=False)
    dates = sorted(r["date"][:10] for r in rows)
    builds = sorted({b for r in rows if (b := build_from_note(r.get("note", "")))})
    footer(fig, [
        f"Xbox Series S as recorded in each CSV host column, Developer Mode. Runs dated {dates[0]} to {dates[-1]}; "
        f"builds named in the run notes: {', '.join(builds) or 'see run notes'}.",
        "Source: bench/benchmark-summary.json rows -> bench/results/ CSVs (per-row file and run date in the README matrix). "
        "Whisker = decode min-max of the recorded repeats.",
        f"Rows from different dates, builds and bench protocols are not a paired comparison; {CLAIM}.",
    ])
    return finish_svg(
        fig,
        "xllama decode and prefill throughput by model and backend, Xbox Series S",
        "Horizontal bars of median decode and prefill tokens per second for catalogue models, coloured by backend, "
        "from the rows bench/benchmark-summary.json selects. " + CLAIM + ".",
    )


def chart_speed_memory(rows) -> str:
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    for r in rows:
        ax.scatter(r["ram"], r["decode"], s=46, color=BACKEND_COLOUR[r["backend_key"]], zorder=3, edgecolor="none")
    ax.set_yscale("log")
    ax.set_xlim(0, max(r["ram"] for r in rows) * 1.12)
    fig.canvas.draw()
    placed = []  # pixel boxes of labels already placed
    cands = [(6, 3, "left"), (6, -11, "left"), (-6, 3, "right"), (-6, -11, "right"), (6, 12, "left"), (6, -20, "left")]
    for r in sorted(rows, key=lambda r: -r["decode"]):
        text = short_label(r).split(" · ")[0] + (" (GPU)" if r["backend_key"] in ("d3d12", "dml") else "")
        px, py = ax.transData.transform((r["ram"], r["decode"]))
        w, h = 4.6 * len(text) + 4, 10
        for dx, dy, ha in cands:
            x0 = px + dx if ha == "left" else px + dx - w
            box = (x0, py + dy, x0 + w, py + dy + h)
            if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
                break
        placed.append(box)
        ax.annotate(text, (r["ram"], r["decode"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.5, color=FG, ha=ha)
    ax.set_xlabel("Peak RAM, MiB (bench peak working set, median)")
    ax.set_ylabel("Decode tok/s (median)")
    ax.set_yticks([10, 20, 50, 100], ["10", "20", "50", "100"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    keys = [k for k in BACKEND_COLOUR if any(r["backend_key"] == k for r in rows)]
    ax.legend([plt.Line2D([], [], marker="o", ls="", color=BACKEND_COLOUR[k]) for k in keys],
              [BACKEND_NAME[k] for k in keys], fontsize=8, frameon=False, loc="upper right")
    ax.set_title("Speed against memory, catalogue models", fontsize=10, loc="left", color=FG)
    dates = sorted(r["date"][:10] for r in rows)
    footer(fig, [
        f"Same rows as the throughput chart: Xbox Series S as recorded, runs dated {dates[0]} to {dates[-1]}, "
        "source bench/benchmark-summary.json -> bench/results/.",
        f"Peak working set is the process during the bench run, not the download size; {CLAIM}.",
    ])
    return finish_svg(
        fig,
        "xllama decode speed against peak memory, Xbox Series S",
        "Scatter of median decode tokens per second against peak working set for catalogue models. " + CLAIM + ".",
    )


def chart_memory_context(cells) -> str:
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    palette = ["#3b82f6", "#f59e0b", "#10b981", "#a855f7", "#ef4444", "#14b8a6", "#ec4899", "#84cc16"]
    # One series per (model, campaign): a model swept on two builds keeps both,
    # labelled with the build, rather than mixing them into one series.
    series: list[tuple[str, str]] = []
    for c in cells:
        key = (c["model"], c["campaign"])
        if key not in series:
            series.append(key)
    models: list[str] = []
    for model, _ in series:
        if model not in models:
            models.append(model)
    models_seen = {m: sum(1 for x, _ in series if x == m) for m in models}
    nth: dict[str, int] = {}
    limit = None
    refused = []
    for model, camp in series:
        mine = [c for c in cells if c["model"] == model and c["campaign"] == camp]
        pts = sorted(
            (int(c["n_ctx"]), int(c["max_private_ws_mb"]))
            for c in mine
            if c["load_status"] == "200" and c["prompt_status"] == "200"
            and c["max_private_ws_mb"] and c["prompt_tokens"]
        )
        # Colour per model; a second build of the same model gets a hollow
        # diamond and its labels below the point.
        colour = palette[models.index(model) % len(palette)]
        k = nth[model] = nth.get(model, -1) + 1
        build = mine[0]["build"]
        label = f"{model} ({build})" if models_seen[model] > 1 else model
        if pts:
            xs, ys = zip(*pts)
            # points only: no line between measured cells
            style = {"marker": "o", "markersize": 6} if k == 0 else {
                "marker": "D", "markersize": 6, "markerfacecolor": "none", "markeredgewidth": 1.4}
            ax.plot(xs, ys, linestyle="none", color=colour, label=label, **style)
            peak: dict[int, int] = {}
            for x, yv in pts:
                peak[x] = max(peak.get(x, 0), yv)
            for x, yv in sorted(peak.items()):
                ax.annotate(f"{yv}", (x, yv), xytext=(4, 4) if k == 0 else (4, -11), textcoords="offset points",
                            fontsize=7, color=FG)
        for c in mine:
            if c["load_status"] == "400":
                refused.append((int(c["n_ctx"]), model, colour))
        limit = limit or next((c["app_limit_mb"] for c in mine if c["app_limit_mb"]), None)
    if limit:
        ax.axhline(limit, color=MUTED, linestyle="--", linewidth=1)
        ax.text(2048, limit, f" app memory limit {limit} MB (run notes)", va="bottom", fontsize=7.5, color=MUTED)
        for x, model, colour in refused:
            ax.scatter([x], [limit], marker="x", s=50, color=colour, zorder=3)
            ax.annotate(f"{model} at {x}: refused before load,\nestimate over the limit (run notes)", (x, limit),
                        xytext=(-4, -26), textcoords="offset points", fontsize=7.5, color=MUTED, ha="right")
    ax.set_xscale("log", base=2)
    ticks = sorted({int(c["n_ctx"]) for c in cells if c["prompt_status"] == "200" or c["load_status"] == "400"})
    ticks = [t for t in ticks if t <= 32768]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("n_ctx (prompt filling most of the window)")
    ax.set_ylabel("Max private working set, MiB")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Memory against context length", fontsize=10, loc="left", color=FG)
    src = sorted({(c["campaign"], c["build"], c["console_tag"]) for c in cells})
    footer(fig, [
        "Sources: " + "; ".join(f"bench/results/{camp}/cells.csv (package {b}, console tag {t})" for camp, b, t in src) + ".",
        "Only cells where the prompt was processed are plotted; the label is the highest peak at that n_ctx. "
        f"Long-context answer quality is not measured here; {CLAIM}.",
    ])
    return finish_svg(
        fig,
        "xllama peak working set against context length, Xbox Series S",
        "Points of maximum private working set in MiB against n_ctx for the committed context sweeps. " + CLAIM + ".",
    )


# ---------------------------------------------------------------- matrix

TAG_DROP = re.compile(r"^(GGUF|QAD|[\d.]+ GB|.*\b(CPU|GPU)\b.*)$")


def tags_of(entry) -> list[str]:
    m = re.search(r"\(([^)]*)\)", entry.get("display", ""))
    return [t.strip() for t in m.group(1).split("·")] if m else []


def matrix_md(rows, catalogue, n_ctx_default: int, released: set[str] | None, cells, readme_models: list[str]) -> tuple[str, str]:
    by_cat: dict[str, list] = {}
    for r in rows:
        by_cat.setdefault(r["catalogue_entry"]["id"], []).append(r)
    ctx_meas: dict[str, list[int]] = {}
    for c in cells:
        if c["load_status"] == "200" and c["prompt_status"] == "200" and c["prompt_tokens"]:
            ctx_meas.setdefault(c["model"], []).append(int(c["n_ctx"]))
    entries = []
    notes = []
    for e in catalogue["models"]:
        role = e.get("role", "")
        kind = e.get("kind", "ort-genai")
        if kind == "diffusion" or role in ("embedding", "transcription", "rerank"):
            continue
        name = e["name"]
        weights = [f for f in e["files"] if f["filename"].endswith((".gguf", ".onnx"))]
        size_mb = round(sum(f["approx_bytes"] for f in e["files"]) / 1e6)
        if kind == "gguf":
            stem = re.sub(r"\.gguf$", "", weights[0]["filename"])
            q = re.search(r"((?:UD-)?I?Q\d(?:_[A-Z0-9]+)*)$", stem, re.I)
            quant = q.group(1) if q else "quant not in file name"
            fmt = ("QAD " if "-QAD-" in stem else "") + f"GGUF {quant}"
        else:
            fmt = "ONNX " + ("int4" if "int4" in name else "fp16" if "fp16" in name else "")
        tags = [t for t in tags_of(e) if not TAG_DROP.match(t)]
        use = "coding" if role == "coding" else "thinking" if "reasoning" in tags else "chat"
        extra = [t for t in tags if t not in ("coding", "reasoning") and not t.endswith("tok")]
        use_cell = use + (f" ({', '.join(extra)})" if extra else "")
        if kind == "gguf":
            ctx = str(e["n_ctx"]) if "n_ctx" in e else f"{n_ctx_default} (app default)"
        else:
            ctx = NOT_MEASURED if "n_ctx" not in e else str(e["n_ctx"])
            ctx = "set by the ONNX export"
        rs = sorted(by_cat.get(name, []), key=lambda r: r["backend_key"])
        def fmt_rows(key, nd=1):
            if not rs:
                return NOT_MEASURED
            parts = []
            for r in rs:
                v = r[key]
                val = NOT_MEASURED if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
                parts.append(f"{val} ({BACKEND_NAME[r['backend_key']]})" if len(rs) > 1 else val)
            return "<br>".join(parts)
        decode = fmt_rows("decode")
        prefill = fmt_rows("prefill")
        ram = fmt_rows("ram")
        backend_single = BACKEND_NAME[rs[0]["backend_key"]] if len(rs) == 1 else ""
        if backend_single:
            decode = f"{decode} ({backend_single})"
        measured = "<br>".join(
            f"[{r['date'][:10]}](bench/results/{r['source']})" for r in rs
        ) or NOT_MEASURED
        tool = (
            f"probed ([run](bench/results/{TOOL_EVIDENCE[name]}/README.md))" if name in TOOL_EVIDENCE else NOT_MEASURED
        )
        ctx_m = ", ".join(str(x) for x in sorted(set(ctx_meas.get(name, [])))) or NOT_MEASURED
        label = e.get("model_name") or name
        if released is not None and name not in released:
            label += " ¹"
            notes.append(name)
        entries.append({
            "label": label, "name": name, "maker": e.get("maker") or "—", "use": use, "use_cell": use_cell,
            "fmt": fmt, "size_mb": size_mb, "ctx": ctx, "decode": decode, "prefill": prefill, "ram": ram,
            "ctx_m": ctx_m, "tool": tool, "measured": measured,
        })
    order = {"chat": 0, "coding": 1, "thinking": 2}
    entries.sort(key=lambda x: (order[x["use"]], x["size_mb"]))
    foot = (
        "Xbox Series S, Developer Mode. Throughput and memory: the rows [`bench/benchmark-summary.json`](bench/benchmark-summary.json) selects, "
        "median of the recorded repeats; dates link to the CSV. Different dates, builds and bench protocols are not a paired comparison. "
        f"{CLAIM[0].upper() + CLAIM[1:]}. "
        "Context: the catalogue value the app opens; every chat GGUF is also capped at its trained context. "
        "Tool calls: every GGUF whose chat template renders tools reports `capabilities.tools` in `/v1/models`; "
        "\"probed\" means a committed on-device tool-call run exists. "
        "Embedding, image and speech models: [model-matrix.md](docs/model-matrix.md)."
    )
    unknown = sorted(set(readme_models) - {x["name"] for x in entries})
    if unknown:
        raise SystemExit(f"readme.models names no catalogue chat entry: {', '.join(unknown)}")
    short = [x for x in entries if x["name"] in readme_models]
    short_foot = (
        "Xbox Series S, Developer Mode, median of the recorded repeats; dates link to the run. "
        "Different dates and builds are not a paired comparison."
    )

    def emit(cols, marker, entries=entries, foot=foot):
        # prettier would re-pad the table and break --check; the block is
        # checked byte for byte by this script instead.
        out = [f"<!-- BEGIN GENERATED {marker} -->",
               "<!-- Generated by scripts/generate-readme-charts.py; do not edit by hand. -->",
               "<!-- prettier-ignore-start -->",
               "| " + " | ".join(h for h, _, _ in cols) + " |",
               "| " + " | ".join(a for _, _, a in cols) + " |"]
        for x in entries:
            out.append("| " + " | ".join(f(x) for _, f, _ in cols) + " |")
        out += ["", foot]
        if any(x["name"] in notes for x in entries):
            out += ["", "¹ In the catalogue on `main`, not in the latest release package yet."]
        out.append("<!-- prettier-ignore-end -->")
        out.append(f"<!-- END GENERATED {marker} -->")
        return "\n".join(out) + "\n"
    model = lambda x: f"{x['label']} `{x['name']}`"
    compact = [
        ("Model", model, "---"), ("Use", lambda x: x["use_cell"], "---"),
        ("Download", lambda x: f"{x['size_mb']} MB", "---:"),
        ("Decode tok/s", lambda x: x["decode"], "---"), ("Measured", lambda x: x["measured"], "---"),
    ]
    cols = [
        ("Model", model, "---"), ("Use", lambda x: x["use_cell"], "---"), ("Weights", lambda x: x["fmt"], "---"),
        ("Download", lambda x: f"{x['size_mb']} MB", "---:"), ("Context", lambda x: x["ctx"], "---:"),
        ("Decode tok/s", lambda x: x["decode"], "---"), ("Peak RAM MiB", lambda x: x["ram"], "---"),
        ("Tool calls on device", lambda x: x["tool"], "---"), ("Measured", lambda x: x["measured"], "---"),
    ]
    full = cols[:1] + [("Maker", lambda x: x["maker"], "---")] + cols[1:6] + [
        ("Prefill tok/s", lambda x: x["prefill"], "---")] + cols[6:7] + [
        ("Long prompt measured at n_ctx", lambda x: x["ctx_m"], "---")] + cols[7:]
    return emit(compact, "README MATRIX", short, short_foot), emit(full, "FULL MODEL MATRIX")


# ---------------------------------------------------------------- outputs

def splice(text: str, marker: str, block: str, where: str) -> str:
    """Replace the generated block between the BEGIN/END markers in text."""
    begin, end = f"<!-- BEGIN GENERATED {marker} -->", f"<!-- END GENERATED {marker} -->"
    if text.count(begin) != 1 or text.count(end) != 1:
        raise SystemExit(f"{where}: expected one {begin} ... {end} block")
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    return head + block.rstrip("\n") + tail


def for_docs(block: str) -> str:
    """Rewrite README-relative links for a page under docs/."""
    return block.replace("](bench/", "](../bench/").replace("](docs/", "](")


def render(repo: Path, release_ref: str | None) -> dict[str, str]:
    """Every generated file, as text, keyed by repo-relative path."""
    setup_style()
    gen = load_generator(repo)
    rows, held, catalogue = summary_rows(gen, repo)
    for r in held:
        print(f"held (Series X): {r['source']}", file=sys.stderr)
    cells = context_sweeps(repo, readme_policy(repo).get("context_sweeps", []))
    compact, full = matrix_md(rows, catalogue, default_n_ctx(repo), release_names(repo, release_ref), cells,
                              readme_policy(repo)["models"])
    readme = (repo / "README.md").read_text(encoding="utf-8")
    bench = (repo / "docs/benchmarks.md").read_text(encoding="utf-8")
    return {
        SVG_OUTPUTS[0]: chart_decode(rows),
        SVG_OUTPUTS[1]: chart_speed_memory(rows),
        SVG_OUTPUTS[2]: chart_memory_context(cells),
        "README.md": splice(readme, README_MARKER, compact, "README.md"),
        "docs/benchmarks.md": splice(bench, FULL_MARKER, for_docs(full), "docs/benchmarks.md"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=ROOT, help="xllama checkout (default: this one)")
    ap.add_argument("--release-ref", default=None,
                    help="git ref of the latest release (default: readme.release_ref in the policy)")
    ap.add_argument("--check", action="store_true", help="fail if any output differs from what is on disk")
    a = ap.parse_args()
    repo = a.repo.resolve()
    ref = a.release_ref or readme_policy(repo).get("release_ref")
    outputs = render(repo, ref)
    stale = []
    for rel, text in outputs.items():
        p = repo / rel
        if a.check:
            on_disk = p.read_text(encoding="utf-8") if p.exists() else ""
            if not p.exists() or not same_output(rel, on_disk, text):
                stale.append(rel)
                # Show what differs, so a stale file in CI can be read from the log (#1258).
                diff = difflib.unified_diff(
                    on_disk.splitlines(), text.splitlines(), f"a/{rel}", f"b/{rel}", lineterm=""
                )
                for i, line in enumerate(diff):
                    if i == 80:
                        print("... (diff truncated)", file=sys.stderr)
                        break
                    print(line, file=sys.stderr)
            continue
        if p.exists() and same_output(rel, p.read_text(encoding="utf-8"), text):
            continue  # an equivalent SVG is not rewritten for a float tie
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        print(f"updated {rel}")
    if stale:
        print("stale README charts or model matrix: " + ", ".join(stale), file=sys.stderr)
        print("run: python3 scripts/generate-readme-charts.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
