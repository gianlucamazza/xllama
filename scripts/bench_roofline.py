#!/usr/bin/env python3
"""Hardware peaks and derived decode bandwidth for the benchmark summary.

`bench/hardware-peaks.json` holds the roofline denominators per SKU and path.
Its documented home is docs/uwp-constraints.md §14d; check-coherence.py fails
when that table and the JSON drift. generate-benchmark-summary.py uses the pure
functions below to derive, for each Series S/X decode row, the weight bytes per
token, the achieved GB/s and the fraction of the applicable peaks.

Every derived figure fails closed: a missing input gives no number and a
reason, never zero.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
KINDS = ("nominal", "measured", "derived", "NOT_MEASURED")
# Path id -> (unit, kind a present value must carry).
PATHS = {
    "dram_nominal": ("GB/s", "nominal"),
    "cpu_read_measured": ("GB/s", "measured"),
    "gpu_read_measured": ("GB/s", "measured"),
    "int8_compute": ("TOPS", "derived"),
    "fp16_compute": ("TFLOPS", "derived"),
}
PATH_LABELS = {
    "dram_nominal": "DRAM bus, nominal",
    "cpu_read_measured": "CPU read ceiling, measured",
    "gpu_read_measured": "GPU read ceiling, measured",
    "int8_compute": "GPU int8 compute, derived",
    "fp16_compute": "GPU fp16 compute, derived",
}
# Bench CSV `backend` value -> execution path whose read ceiling applies.
BACKEND_PATHS = {
    "cpu": "cpu",
    "ort-genai-cpu": "cpu",
    "d3d12": "gpu",
    "ort-genai-dml": "gpu",
}

PEAKS_BEGIN = "<!-- BEGIN HARDWARE PEAKS (bench/hardware-peaks.json) -->"
PEAKS_END = "<!-- END HARDWARE PEAKS -->"
ROOFLINE_BEGIN = "<!-- BEGIN GENERATED DECODE ROOFLINE -->"
ROOFLINE_END = "<!-- END GENERATED DECODE ROOFLINE -->"


def _positive_number(value) -> bool:
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and value > 0
    )


EVIDENCE_ROOTS = ("bench/results/", "docs/research/evidence/")


def source_is_evidence(source) -> bool:
    """A measured value must cite a committed raw record, not a doc that quotes it."""
    return isinstance(source, str) and source.startswith(EVIDENCE_ROOTS)


def heading_anchors(markdown: str) -> set[str]:
    """GitHub-style heading anchors: lowercase, punctuation dropped, spaces to
    hyphens; link text kept, fenced code skipped, repeats suffixed -1, -2, ...

    The one heading-slug helper: check-coherence.py resolves matrix links with it.
    """
    anchors = set()
    seen: dict[str, int] = {}
    fenced = False
    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        match = None if fenced else re.match(r"#{1,6}\s+(.*?)\s*#*\s*$", line)
        if match:
            title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", match.group(1))
            slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
            n = seen.get(slug, 0)
            seen[slug] = n + 1
            anchors.add(slug if n == 0 else f"{slug}-{n}")
    return anchors


def validate_peaks(data, root: Path | None = None) -> None:
    """Raise ValueError unless `data` is a well-formed schema-1 peaks file.

    With `root`, every `source` must name a file under it (an optional
    `#anchor` is ignored).
    """
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("hardware peaks: unsupported schema")
    skus = data.get("skus")
    if not isinstance(skus, dict) or not skus:
        raise ValueError("hardware peaks: skus must be a non-empty object")
    seen_tags: dict[str, str] = {}
    for sku, spec in skus.items():
        if not isinstance(spec, dict):
            raise ValueError(f"hardware peaks: {sku} must be an object")
        if not isinstance(spec.get("label"), str) or not spec["label"].strip():
            raise ValueError(f"hardware peaks: {sku}.label must be a non-empty string")
        tags = spec.get("host_tags")
        if not isinstance(tags, list) or not tags:
            raise ValueError(f"hardware peaks: {sku}.host_tags must be a non-empty list")
        for tag in tags:
            if not isinstance(tag, str) or not tag.strip():
                raise ValueError(f"hardware peaks: {sku}.host_tags holds a non-string")
            if tag in seen_tags:
                raise ValueError(f"hardware peaks: host tag {tag} in {seen_tags[tag]} and {sku}")
            seen_tags[tag] = sku
        paths = spec.get("paths")
        if not isinstance(paths, dict) or set(paths) != set(PATHS):
            raise ValueError(f"hardware peaks: {sku}.paths must be exactly {sorted(PATHS)}")
        for path, entry in paths.items():
            _validate_entry(f"{sku}.{path}", entry, *PATHS[path], root)


def _validate_entry(name: str, entry, unit: str, kind: str, root: Path | None) -> None:
    if not isinstance(entry, dict):
        raise ValueError(f"hardware peaks: {name} must be an object")
    if entry.get("unit") != unit:
        raise ValueError(f"hardware peaks: {name}.unit must be {unit}")
    if entry.get("kind") not in KINDS:
        raise ValueError(f"hardware peaks: {name}.kind must be one of {KINDS}")
    if not isinstance(entry.get("note", ""), str):
        raise ValueError(f"hardware peaks: {name}.note must be a string")
    value = entry.get("value")
    if value is None:
        if entry["kind"] != "NOT_MEASURED":
            raise ValueError(f"hardware peaks: {name} is null, so kind must be NOT_MEASURED")
        return
    if not _positive_number(value):
        raise ValueError(f"hardware peaks: {name}.value must be a positive finite number")
    if entry["kind"] != kind:
        raise ValueError(f"hardware peaks: {name}.kind must be {kind}")
    if kind == "measured" and not source_is_evidence(entry.get("source")):
        raise ValueError(f"hardware peaks: {name} is measured, so its source must be raw evidence")
    if kind == "derived" and not entry.get("note", "").strip():
        raise ValueError(f"hardware peaks: {name} is derived and needs the derivation in note")
    source = entry.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"hardware peaks: {name} has a value and no source")
    if root is not None:
        path, _, anchor = source.partition("#")
        if not (root / path).is_file():
            raise ValueError(f"hardware peaks: {name}.source {source} does not exist")
        if anchor and anchor not in heading_anchors((root / path).read_text(encoding="utf-8")):
            raise ValueError(f"hardware peaks: {name}.source anchor #{anchor} is not a heading")


def load_peaks(path: Path, root: Path | None = None) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_peaks(data, root)
    return data


def sku_for_host(host: str, peaks: dict) -> str | None:
    """SKU whose host tag the CSV `host` column carries, or None (host rows)."""
    for sku, spec in peaks["skus"].items():
        for tag in spec["host_tags"]:
            if host == tag or host.startswith(tag + "-"):
                return sku
    return None


def bytes_per_token(model_bytes) -> int | None:
    """Upper bound of weight traffic per decoded token: the whole weight file.

    It excludes KV-cache and activation traffic, and it overstates rows whose
    weights are not all read per token (get_rows embeddings, MoE experts).
    """
    if type(model_bytes) is not int or model_bytes <= 0:
        return None
    return model_bytes


def parse_utc(text) -> datetime | None:
    """An ISO-8601 timestamp with an explicit offset, as UTC, or None."""
    if not isinstance(text, str):
        return None
    try:
        value = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return value.astimezone(timezone.utc) if value.tzinfo else None


def quant_matches_file(quant: str, filename: str) -> bool:
    """The CSV quant is the file name's final `-`-separated token(s), exactly."""
    stem = filename[: -len(".gguf")] if filename.endswith(".gguf") else filename
    return bool(quant) and stem.lower().endswith("-" + quant.lower())


def catalogue_weights(binding, csv_model: str, csv_quant: str, first_run, manifest: dict):
    """Exact weight-file bytes from a catalogue GGUF pin, or (None, reason).

    `binding` is the policy row's `weights` object, {"catalogue": id, "sha256": sha,
    "pinned": UTC time of the commit that introduced that sha256 in the catalogue}
    (check-coherence.py verifies `pinned` against git history). It must name the
    CSV row's model id; the entry must hold exactly one `.gguf` file whose name ends
    in the CSV quant; the pin must still have the declared sha256 (a later re-pin
    fails closed); and the earliest matched run must not precede `pinned`. The app
    treats a pinned file as complete only when its size equals `approx_bytes`
    (include/xllama/model_file_plan.h), so a pinned `approx_bytes` is the exact size.
    """
    if not isinstance(binding, dict) or not binding.get("catalogue") or not binding.get("sha256"):
        return None, "no sidecar or catalogue weights binding"
    model_id = binding["catalogue"]
    if model_id != csv_model:
        return None, f"catalogue id {model_id} is not the CSV model {csv_model}"
    pinned = parse_utc(binding.get("pinned"))
    if pinned is None:
        return None, f"catalogue binding {model_id} has no UTC pinned time"
    if first_run is None:
        return None, "CSV run time is not an ISO-8601 UTC timestamp"
    if first_run < pinned:
        return None, f"run precedes the catalogue pin of {model_id}"
    entry = next((m for m in manifest.get("models", []) if m.get("name") == model_id), None)
    if entry is None:
        return None, f"catalogue has no entry {model_id}"
    ggufs = [f for f in entry.get("files", []) if f.get("filename", "").endswith(".gguf")]
    if len(ggufs) != 1:
        return None, f"catalogue {model_id} has no single GGUF weight file"
    pin = ggufs[0]
    if not quant_matches_file(csv_quant, pin["filename"]):
        return None, f"CSV quant {csv_quant} is not the catalogue file {pin['filename']}"
    if pin.get("sha256") != binding["sha256"]:
        return None, f"catalogue {model_id} sha256 differs from the policy binding"
    size = bytes_per_token(pin.get("approx_bytes"))
    if size is None:
        return None, f"catalogue {model_id} declares no file size"
    return size, f"catalogue:{model_id} {pin['sha256'][:8]}"


def sidecar_weights(sidecar: dict, binding, csv_model: str, csv_quant: str, sku: str, peaks: dict):
    """model_bytes from a validated schema-1 sidecar, or (None, reason) on a mismatch."""
    if sidecar.get("model") != csv_model:
        return None, f"sidecar model {sidecar.get('model')} is not the CSV model {csv_model}"
    if sidecar.get("quant") != csv_quant:
        return None, f"sidecar quant {sidecar.get('quant')} is not the CSV quant {csv_quant}"
    if sku_for_host(sidecar.get("hardware", ""), peaks) != sku:
        return None, f"sidecar hardware {sidecar.get('hardware')} is not the CSV SKU {sku}"
    if isinstance(binding, dict) and binding.get("sha256"):
        if sidecar.get("model_sha256") != binding["sha256"]:
            return None, "sidecar model_sha256 differs from the catalogue binding"
    size = bytes_per_token(sidecar.get("model_bytes"))
    return (size, "sidecar") if size is not None else (None, "sidecar has no model_bytes")


def weight_bytes(row: dict, sku: str, peaks: dict, manifest: dict):
    """(bytes, source, reason). A sidecar that matches the run wins over a binding.

    A sidecar that disagrees with the CSV rows or the binding fails closed; it
    does not fall back to the catalogue.
    """
    models, quants = row.get("csv_models") or set(), row.get("csv_quants") or set()
    if len(models) != 1 or len(quants) != 1:
        return None, "", "matched CSV rows disagree on model or quant"
    model, quant = next(iter(models)), next(iter(quants))
    binding = row.get("weights")
    if row.get("sidecar") is not None:
        size, note = sidecar_weights(row["sidecar"], binding, model, quant, sku, peaks)
    elif binding is None:
        return None, "", "no sidecar or catalogue weights binding"
    else:
        times = [parse_utc(text) for text in row.get("csv_dates") or ()]
        first_run = None if not times or None in times else min(times)
        size, note = catalogue_weights(binding, model, quant, first_run, manifest)
    return (size, note, "") if size is not None else (None, "", note)


def weight_gbs(bytes_token: int | None, decode_tok_s) -> float | None:
    """File bytes × decode tok/s: bounds weight traffic only (no KV, no activations)."""
    if bytes_token is None or not _positive_number(decode_tok_s):
        return None
    return bytes_token * decode_tok_s / 1e9


def fraction(achieved: float | None, entry: dict) -> float | None:
    value = entry.get("value") if isinstance(entry, dict) else None
    if achieved is None or not _positive_number(value):
        return None
    return achieved / value


def roofline_row(row: dict, peaks: dict, manifest: dict) -> dict:
    """Derived decode bandwidth for one resolved summary row.

    `row` carries sets from the matched CSV rows (`hosts`, `csv_backends`,
    `csv_models`, `csv_quants`, `csv_dates`), the policy's `backend_key`,
    optional `weights` binding and `roofline_exclude`, the validated `sidecar`
    (or None) and `decode`. Returns None for rows that must not be compared
    with any Series peak.
    """
    hosts = row.get("hosts") or set()
    skus = {sku_for_host(host, peaks) for host in hosts}
    if not hosts or skus == {None}:
        return None  # host/Linux row: never compared with Series peaks
    out = {
        "sku": None,
        "path": None,
        "bytes": None,
        "bytes_source": "",
        "gbs": None,
        "fractions": {},
        "reason": "",
    }
    if len(skus) != 1:
        out["reason"] = "rows from more than one SKU"
        return out
    out["sku"] = next(iter(skus))
    backends = row.get("csv_backends") or set()
    paths = {BACKEND_PATHS.get(backend) for backend in backends}
    if len(paths) != 1 or None in paths:
        out["reason"] = f"unknown backend {sorted(backends)}"
        return out
    path = next(iter(paths))
    if (row.get("backend_key") == "dml") != (path == "gpu" and "ort-genai-dml" in backends):
        out["reason"] = f"policy backend {row.get('backend_key')} disagrees with CSV {sorted(backends)}"
        return out
    out["path"] = path
    if row.get("roofline_exclude"):
        out["reason"] = row["roofline_exclude"]
        return out
    out["bytes"], out["bytes_source"], reason = weight_bytes(row, out["sku"], peaks, manifest)
    if out["bytes"] is None:
        out["reason"] = reason
        return out
    out["gbs"] = weight_gbs(out["bytes"], row.get("decode"))
    sku_paths = peaks["skus"][out["sku"]]["paths"]
    for key in (f"{path}_read_measured", "dram_nominal"):
        out["fractions"][key] = fraction(out["gbs"], sku_paths[key])
    missing = [PATH_LABELS[k].split(",")[0] for k, v in out["fractions"].items() if v is None]
    if missing:
        out["reason"] = " and ".join(missing) + " not measured"
    return out


def _cell(value: float | None, fmt: str) -> str:
    return "—" if value is None else format(value, fmt)


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.0f}%"


def roofline_markdown(rows: list[dict], peaks: dict, manifest: dict) -> str:
    """Generated block for docs/benchmarks.md; host rows are left out."""
    lines = [
        ROOFLINE_BEGIN,
        "<!-- Generated by scripts/generate-benchmark-summary.py; do not edit by hand. -->",
        "| Model | Quant | Backend | SKU | Decode tok/s | Weight MB/token (file size) "
        "| Weight bytes source | Weight GB/s (file bytes × tok/s) | % of measured read ceiling "
        "| % of DRAM nominal | Not derived because |",
        "| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for row in sorted(rows, key=lambda item: item["decode"], reverse=True):
        derived = roofline_row(row, peaks, manifest)
        if derived is None:
            continue
        sku = derived["sku"]
        label = peaks["skus"][sku]["label"] if sku else "—"
        path = derived["path"]
        ceiling = derived["fractions"].get(f"{path}_read_measured") if path else None
        bytes_mb = None if derived["bytes"] is None else derived["bytes"] / 1e6
        name = f"{row['label']} ({row['label_note']})" if row.get("label_note") else row["label"]
        lines.append(
            f"| {name} | {row['quant']} | {row['backend_label']} | {label} "
            f"| {row['decode']:.1f} | {_cell(bytes_mb, '.0f')} "
            f"| {derived['bytes_source'] or '—'} | {_cell(derived['gbs'], '.1f')} "
            f"| {_pct(ceiling)} | {_pct(derived['fractions'].get('dram_nominal'))} "
            f"| {derived['reason'] or ''} |"
        )
    lines.append(ROOFLINE_END)
    return "\n".join(lines)


def peaks_markdown(peaks: dict) -> str:
    """The coherence-checked table in docs/uwp-constraints.md §14d."""
    lines = [
        PEAKS_BEGIN,
        "<!-- Checked against bench/hardware-peaks.json by scripts/check-coherence.py. -->",
        "| SKU | Path | Value | Kind | Source | Note |",
        "| --- | --- | ---: | --- | --- | --- |",
    ]
    for spec in peaks["skus"].values():
        for path in PATHS:
            entry = spec["paths"][path]
            value = entry["value"]
            cell = "—" if value is None else f"{value:g} {entry['unit']}"
            source = f"`{entry['source']}`" if entry.get("source") else "—"
            lines.append(
                f"| {spec['label']} | {PATH_LABELS[path]} | {cell} | {entry['kind']} | {source} "
                f"| {entry.get('note', '')} |"
            )
    lines.append(PEAKS_END)
    return "\n".join(lines)


def extract_block(text: str, begin: str, end: str) -> str | None:
    start = text.find(begin)
    finish = text.find(end, start + len(begin)) if start >= 0 else -1
    if start < 0 or finish < 0:
        return None
    return text[start : finish + len(end)]
