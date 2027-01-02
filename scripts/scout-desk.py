#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""T0 desk funnel row for a Hugging Face candidate (docs/phase16-model-scouting.md).

Runs the mechanical part of the screening funnel with zero model downloads:

- F0 dedup: the candidate's name in the scouting docs or the catalogue;
- F1 size: each GGUF file's size times the load factor against the peak gate;
- F2 architecture: the GGUF ``general.architecture`` (or the config's
  ``model_type``) against the llama.cpp pin's architecture table *and* its
  model factory, so an arch name with no builder does not pass;
- F3 chat template: the closest xllama renderer family, always REVIEW;
- F4 licence: the card's licence and ``gated`` flag against the F4 table;
- F5 surface fit: left to the reviewer.

Every number comes from a file size, a config value or the docs; none is a
Series S measurement. The gate and the load factor are read from the docs that
own them (uwp-constraints.md §14b and the F1 section of the scouting doc), and
the architecture table from the checked-out pin, so this script holds no copy.

Examples:
  scripts/scout-desk.py --lookup Qwen/Qwen3.5-35B-A3B
  scripts/scout-desk.py Nanbeige/Nanbeige4.3-3B-GGUF
  scripts/scout-desk.py --n-ctx 4096 --format json org/a-GGUF org/b
  scripts/scout-desk.py --metadata-dir saved/ org/a-GGUF   # offline
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co"
MIB = 1024 * 1024
F0_DOCS = (
    "docs/model-matrix.md",
    "docs/research/moe-streaming-candidates.md",
    "docs/model-selection.md",
    "docs/phase7-hypotheses.md",
    "docs/phase15-re-opt.md",
    "docs/phase16-model-scouting.md",
)


# ---- facts read from their owning files -------------------------------------


def peak_gate_mib(constraints_md: str) -> int:
    """The §14b product peak gate, from its heading in uwp-constraints.md."""
    m = re.search(r"^### §14b\b.*?:\s*([0-9][0-9,]*)\s*MiB", constraints_md, re.M)
    if not m:
        raise ValueError("uwp-constraints.md: no '### §14b … <n> MiB' heading")
    return int(m.group(1).replace(",", ""))


def load_factor(scouting_md: str) -> float:
    """The F1 GGUF load overhead factor (`weights_MB × <f>`)."""
    m = re.search(r"est_console_peak_MB\s*=\s*weights_MB\s*[×x*]\s*([0-9.]+)", scouting_md)
    if not m:
        raise ValueError("phase16-model-scouting.md: no 'est_console_peak_MB = weights_MB × <f>'")
    return float(m.group(1))


def pin_architectures(arch_cpp: str, model_cpp: str) -> dict[str, bool]:
    """Arch name -> whether the pin's model factory builds it.

    Names come from LLM_ARCH_NAMES (llama-arch.cpp). An arch is built when its
    enum has a `case` in llama_model_mapping (llama-model.cpp); a builder file
    named after the arch is not required, since several share one.
    """
    start = arch_cpp.find("LLM_ARCH_NAMES")
    if start < 0:
        raise ValueError("llama-arch.cpp: LLM_ARCH_NAMES not found")
    table = arch_cpp[start : arch_cpp.find("};", start)]
    names = dict(re.findall(r"\{\s*(LLM_ARCH_\w+)\s*,\s*\"([^\"]+)\"\s*\}", table))
    start = model_cpp.find("llama_model_mapping(")
    if start < 0:
        raise ValueError("llama-model.cpp: llama_model_mapping not found")
    end = model_cpp.find("\n}\n", start)
    built = set(re.findall(r"case\s+(LLM_ARCH_\w+)\s*:", model_cpp[start:end]))
    return {name: enum in built for enum, name in names.items() if enum != "LLM_ARCH_UNKNOWN"}


def catalogue_ids(manifest: dict) -> list[str]:
    return [m.get("name", "") for m in manifest.get("models", [])]


# ---- the funnel ----------------------------------------------------------------


def candidate_terms(repo: str) -> list[str]:
    """Lower-case search terms: the repo basename, without a -GGUF suffix."""
    base = repo.split("/")[-1].lower()
    base = re.sub(r"[-_.]gguf$", "", base)
    terms = [base]
    loose = re.sub(r"[-_.]?(instruct|it|chat)$", "", base)
    if loose and loose != base:
        terms.append(loose)
    return terms


def references(repo: str, docs: dict[str, str], manifest_text: str) -> list[str]:
    terms = candidate_terms(repo)
    hits = []
    for path, text in sorted(docs.items()) + [("uwp/models/manifest.json", manifest_text)]:
        low = text.lower()
        for term in terms:
            if term in low:
                line = low[: low.index(term)].count("\n") + 1
                hits.append(f"{path}:{line}")
                break
    return hits


def f0_dedup(repo: str, docs: dict[str, str], manifest_text: str) -> dict:
    hits = references(repo, docs, manifest_text)
    if hits:
        return {"verdict": "REVIEW", "why": "already named in " + ", ".join(hits) +
                "; a reopen needs a new fact (quant, pin or measurement)"}
    return {"verdict": "PASS", "why": "not in the scouting docs or the catalogue"}


def gguf_files(tree: list[dict]) -> list[tuple[str, int]]:
    out = []
    for f in tree:
        path = f.get("path", "")
        if f.get("type", "file") == "file" and path.lower().endswith(".gguf"):
            size = (f.get("lfs") or {}).get("size") or f.get("size") or 0
            out.append((path, int(size)))
    return sorted(out, key=lambda x: x[1])


def is_projector(path: str) -> bool:
    return "mmproj" in path.lower()


def f1_size(files: list[tuple[str, int]], gate_mib: int, factor: float,
            kv_bytes_per_token: int | None, n_ctx: int) -> dict:
    weights = [(p, s) for p, s in files if not is_projector(p)]
    if not weights:
        return {"verdict": "REVIEW", "why": "no GGUF weight file in this repository", "files": []}
    kv_mib = kv_bytes_per_token * n_ctx / MIB if kv_bytes_per_token else None
    rows = []
    for path, size in weights:
        est = size / MIB * factor
        row = {"file": path, "bytes": size, "est_peak_mib": round(est), "fits": est <= gate_mib}
        if kv_mib is not None:
            row["est_peak_with_kv_mib"] = round(est + kv_mib)
            row["fits_with_kv"] = est + kv_mib <= gate_mib
        rows.append(row)
    fitting = [r for r in rows if r["fits"]]
    if not fitting:
        smallest = rows[0]
        return {"verdict": "REJECT", "files": rows,
                "why": f"smallest weight file {smallest['file']} estimates "
                       f"{smallest['est_peak_mib']} MiB (size × {factor}), over {gate_mib}"}
    best = fitting[-1]
    why = (f"{len(fitting)}/{len(rows)} files fit; largest that fits: {best['file']} "
           f"at {best['est_peak_mib']} MiB (size × {factor}, gate {gate_mib})")
    verdict = "PASS"
    if kv_mib is not None:
        # Not part of the F1 rule: the weights-only estimate misses the KV
        # cache, which grows with n_ctx (#1266). Reported, and a REVIEW when no
        # file fits with it.
        why += f"; F16 KV at n_ctx {n_ctx} adds {round(kv_mib)} MiB: "
        with_kv = [r for r in rows if r["fits_with_kv"]]
        if with_kv:
            why += (f"largest that fits with it: {with_kv[-1]['file']} at "
                    f"{with_kv[-1]['est_peak_with_kv_mib']} MiB")
        else:
            verdict = "REVIEW"
            why += "no file fits with it"
    return {"verdict": verdict, "why": why, "files": rows}


def kv_bytes_per_token(config: dict) -> int | None:
    """F16 K+V bytes per token for a plain attention stack, from config.json.

    None when the config lacks the fields or describes a hybrid/recurrent stack
    (layer_types, a per-layer pattern): those need the model's own accounting.
    """
    cfg = config.get("text_config") or config
    layers = cfg.get("num_hidden_layers")
    heads = cfg.get("num_attention_heads")
    kv_heads = cfg.get("num_key_value_heads") or heads
    head_dim = cfg.get("head_dim") or (cfg.get("hidden_size", 0) // heads if heads else None)
    if not (isinstance(layers, int) and isinstance(kv_heads, int) and isinstance(head_dim, int)):
        return None
    if cfg.get("layer_types") or cfg.get("layers_block_type") or cfg.get("hybrid_override_pattern"):
        return None
    return 2 * layers * kv_heads * head_dim * 2


def normalise_arch(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def f2_arch(gguf_arch: str | None, model_type: str | None, pin: dict[str, bool]) -> dict:
    if gguf_arch:
        if gguf_arch not in pin:
            return {"verdict": "REJECT", "arch": gguf_arch,
                    "why": f"GGUF arch '{gguf_arch}' is not in the pin's LLM_ARCH_NAMES"}
        if not pin[gguf_arch]:
            return {"verdict": "REJECT", "arch": gguf_arch,
                    "why": f"'{gguf_arch}' is named by the pin but has no model builder"}
        return {"verdict": "PASS", "arch": gguf_arch, "why": f"'{gguf_arch}' is built by the pin"}
    if model_type:
        matches = [n for n in pin if normalise_arch(n) == normalise_arch(model_type)]
        if matches and pin[matches[0]]:
            return {"verdict": "REVIEW", "arch": matches[0],
                    "why": f"HF model_type '{model_type}' looks like pin arch '{matches[0]}'; "
                           "confirm on a converted GGUF"}
        return {"verdict": "REVIEW", "arch": None,
                "why": f"HF model_type '{model_type}' has no same-named arch at the pin; "
                       "check convert_hf_to_gguf.py and upstream master"}
    return {"verdict": "REVIEW", "arch": None, "why": "no GGUF metadata and no config.json"}


# (marker, family) in match order: the most specific marker first.
RENDERER_MARKERS = (
    ("<｜User｜>", "DeepSeekR1"),
    ("<|turn>", "Gemma (Gemma 4 turns)"),
    ("<start_of_turn>", "Gemma"),
    ("<|start_header_id|>", "Llama3"),
    ("<|start_of_role|>", "Granite"),
    ("<|im_start|>", "ChatML family (ChatML / Granite42 / Lfm3 / SmolLM3)"),
    ("<|user|>", "Phi3 / Olmoe family"),
)


def f3_template(template: str | None) -> dict:
    if not template:
        return {"verdict": "REVIEW", "family": None, "thinking": False, "tools": False,
                "why": "no chat template in the metadata"}
    family = next((fam for marker, fam in RENDERER_MARKERS if marker in template), None)
    thinking = "<think>" in template or "enable_thinking" in template
    tools = "tools" in template
    parts = [f"closest renderer: {family}" if family else "no known renderer: new renderer cost"]
    if thinking:
        parts.append("reasons by default unless the id says so (thinking / a1b)")
    if tools:
        parts.append("template declares tools")
    return {"verdict": "REVIEW", "family": family, "thinking": thinking, "tools": tools,
            "why": "; ".join(parts)}


PERMISSIVE = {"apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause"}
NONCOMMERCIAL = re.compile(r"(^|-)nc($|-)|non-?commercial|research", re.I)


def f4_licence(card: dict, gated) -> dict:
    lic = str(card.get("license") or "").strip().lower()
    name = str(card.get("license_name") or "").strip()
    if gated:
        return {"verdict": "REJECT", "licence": lic or None,
                "why": f"gated ({gated}): the in-app downloader is anonymous"}
    if lic in PERMISSIVE:
        return {"verdict": "PASS", "licence": lic, "why": f"{lic}: may be re-hosted"}
    if NONCOMMERCIAL.search(lic) or NONCOMMERCIAL.search(name):
        return {"verdict": "REJECT", "licence": lic or name,
                "why": "non-commercial or research-only, unless an explicit read says otherwise"}
    label = name or lic or "not stated"
    return {"verdict": "REVIEW", "licence": label,
            "why": f"'{label}': read it against the F4 table and model-selection.md"}


def funnel_row(repo: str, info: dict, tree: list[dict], config: dict, ctx: dict,
               n_ctx: int) -> dict:
    gguf = info.get("gguf") or {}
    card = info.get("cardData") or {}
    model_type = (info.get("config") or {}).get("model_type") or config.get("model_type")
    row = {
        "repo": repo,
        "revision": (info.get("sha") or "")[:8] or None,
        "F0": f0_dedup(repo, ctx["docs"], ctx["manifest_text"]),
        "F1": f1_size(gguf_files(tree), ctx["gate_mib"], ctx["factor"],
                      kv_bytes_per_token(config), n_ctx),
        "F2": f2_arch(gguf.get("architecture"), model_type, ctx["pin"]),
        "F3": f3_template(gguf.get("chat_template") or
                          (info.get("config") or {}).get("tokenizer_config", {}).get("chat_template")),
        "F4": f4_licence(card, info.get("gated")),
        "F5": {"verdict": "HUMAN", "why": "surface fit and workstream S-gate are a reviewer call"},
    }
    verdicts = [row[k]["verdict"] for k in ("F0", "F1", "F2", "F3", "F4")]
    row["desk"] = ("REJECT" if "REJECT" in verdicts else
                   "PASS (F5 open)" if all(v == "PASS" for v in verdicts) else "REVIEW")
    return row


# ---- I/O -------------------------------------------------------------------------


def local_sources(root: Path, *, require_all: bool = True) -> tuple[dict[str, str], str]:
    docs = {p: (root / p).read_text(encoding="utf-8") for p in F0_DOCS
            if require_all or (root / p).exists()}
    return docs, (root / "uwp/models/manifest.json").read_text(encoding="utf-8")


def lookup(root: Path, queries: list[str], output: str) -> None:
    """Report textual leads and exact bundled IDs separately. No Hub or submodule."""
    docs, manifest = local_sources(root)
    ids = {name.lower(): name for name in catalogue_ids(json.loads(manifest)) if name}
    rows = [{
        "query": q,
        "catalogue_id": ids.get(q.lower()),
        "references": references(q, docs, manifest),
    } for q in queries]
    if output == "json":
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return
    print("Local references only. A mention does not establish runtime support.\n")
    for row in rows:
        print(f"- `{row['query']}` — exact catalogue ID: {row['catalogue_id'] or 'no exact match'}")
        for hit in row["references"]:
            print(f"  - `{hit}`")


def load_context(root: Path) -> dict:
    docs, manifest_text = local_sources(root, require_all=False)
    return {
        "docs": docs,
        "manifest_text": manifest_text,
        "gate_mib": peak_gate_mib((root / "docs/uwp-constraints.md").read_text(encoding="utf-8")),
        "factor": load_factor((root / "docs/phase16-model-scouting.md").read_text(encoding="utf-8")),
        "pin": pin_architectures(
            (root / "llama.cpp/src/llama-arch.cpp").read_text(encoding="utf-8"),
            (root / "llama.cpp/src/llama-model.cpp").read_text(encoding="utf-8")),
    }


def fetch_json(url: str, timeout: float = 30.0):
    req = urllib.request.Request(url, headers={"User-Agent": "xllama-scout-desk"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def fetch_candidate(repo: str, base_model_config: bool = True) -> tuple[dict, list, dict]:
    quoted = urllib.parse.quote(repo, safe="/")
    info = fetch_json(f"{HF}/api/models/{quoted}")
    tree = fetch_json(f"{HF}/api/models/{quoted}/tree/main?recursive=1")
    config = {}
    sources = [repo]
    base = (info.get("cardData") or {}).get("base_model")
    if base_model_config and isinstance(base, str):
        sources.append(base)
    for src in sources:
        try:
            config = fetch_json(f"{HF}/{urllib.parse.quote(src, safe='/')}/raw/main/config.json")
            break
        except Exception:  # noqa: BLE001 - a missing config is a REVIEW, not a crash
            continue
    return info, tree, config


def load_offline(directory: Path, repo: str) -> tuple[dict, list, dict]:
    stem = repo.replace("/", "__")

    def read(suffix, default):
        path = directory / f"{stem}{suffix}"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default

    return read(".info.json", {}), read(".tree.json", []), read(".config.json", {})


def markdown(rows: list[dict], n_ctx: int, ctx: dict) -> str:
    out = [
        f"Desk funnel (scripts/scout-desk.py): gate {ctx['gate_mib']} MiB, load factor "
        f"{ctx['factor']}, KV at n_ctx {n_ctx}. File sizes, config values and card "
        "metadata only; none is a Series S measurement.",
        "",
        "| Candidate | F0 | F1 | F2 | F3 | F4 | Desk |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        cells = [f"{r[k]['verdict']}: {r[k]['why']}".replace("|", "\\|")
                 for k in ("F0", "F1", "F2", "F3", "F4")]
        repo = f"[{r['repo']}]({HF}/{r['repo']})"
        if r.get("revision"):
            repo += f" @ `{r['revision']}`"
        out.append(f"| {repo} | " + " | ".join(cells) + f" | **{r['desk']}** |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("repos", nargs="+", help="org/name, or local model names with --lookup")
    ap.add_argument("--n-ctx", type=int, default=2048, help="context for the KV term (default 2048)")
    ap.add_argument("--format", choices=("markdown", "json"), default="markdown")
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--lookup", action="store_true",
                        help="find local references and exact catalogue IDs offline (F0 only)")
    source.add_argument("--metadata-dir", type=Path,
                        help="read <org>__<name>.{info,tree,config}.json here instead of the Hub")
    ap.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.lookup:
        for query in args.repos:
            if not re.fullmatch(r"(?:[\w.-]+/)?[\w.-]+", query):
                ap.error(f"invalid model name: {query!r}")
        try:
            lookup(args.root, args.repos, args.format)
        except (OSError, ValueError) as exc:
            print(f"scout-desk: {exc}", file=sys.stderr)
            return 1
        return 0

    ctx = load_context(args.root)
    rows = []
    for repo in args.repos:
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            print(f"scout-desk: not a repo id: {repo!r}", file=sys.stderr)
            return 2
        try:
            data = (load_offline(args.metadata_dir, repo) if args.metadata_dir
                    else fetch_candidate(repo))
        except Exception as exc:  # noqa: BLE001
            print(f"scout-desk: {repo}: {exc}", file=sys.stderr)
            return 1
        rows.append(funnel_row(repo, *data, ctx, args.n_ctx))
    if args.format == "json":
        json.dump(rows, sys.stdout, indent=2, ensure_ascii=False)
        print()
    else:
        sys.stdout.write(markdown(rows, args.n_ctx, ctx))
    return 0


if __name__ == "__main__":
    sys.exit(main())
