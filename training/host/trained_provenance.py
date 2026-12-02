#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Provenance of a model trained on the host, in the console's layout.

A trained model lives on the console in LocalState\\trained\\<id>\\ as
model.gguf (or adapter.gguf), provenance.json and .complete, apart from the
catalogue downloads (include/xllama/trained_model.h). This writes the
provenance.json of that layout (schema 1 for merged weights, schema 2 for a
LoRA adapter applied at load to its base catalogue GGUF) and the sidecar that
says where an uploaded base came from (training\\base-f16.json, read by the
in-app run).

  trained_provenance.py model --id ID --display TEXT --gguf MERGED --method M
      --base-source SRC [--base-id CATALOGUE_ID] [--base-file PATH]
      [--adapter [--scale S]] [--dataset FILE] --out DIR   # DIR/provenance.json
  trained_provenance.py base --source SRC [--base-id CATALOGUE_ID] --out FILE
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = 1
# The first schema that says `adapter` (kTrainedProvenanceSchema).
ADAPTER_SCHEMA = 2
ADAPTER_FILE = "adapter.gguf"
# trained_model_id_valid in src/bridge/trained_model.cpp.
ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def id_valid(model_id: str) -> bool:
    return bool(ID_RE.match(model_id))


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def provenance(
    *,
    model_id: str,
    display: str,
    model_bytes: int,
    method: str,
    base_source: str,
    base_id: str = "",
    base_file: str = "",
    samples: int = 0,
    created: str | None = None,
    adapter: bool = False,
    scale: float = 1.0,
) -> dict:
    if not id_valid(model_id):
        raise ValueError(f"not a trained model id: {model_id!r} (a-z 0-9 . _ -, 1-64)")
    if not display:
        raise ValueError("display must not be empty")
    if model_bytes <= 0:
        raise ValueError("the trained model is empty")
    if not base_source:
        raise ValueError("say where the base came from (--base-source)")
    if adapter and not base_id:
        raise ValueError("an adapter loads on a catalogue model: give its --base-id")
    if adapter and not scale > 0:
        raise ValueError("the adapter scale must be a positive number")
    doc = {
        "schema": ADAPTER_SCHEMA if adapter else SCHEMA,
        "id": model_id,
        "display": display,
        "base": {"id": base_id, "file": base_file, "sha256": "", "source": base_source},
        "method": method,
        "created": created or utc_now(),
        "samples": samples,
        "retention": {"base": 0.0, "trained": 0.0, "limit": 0.0},
        "model_bytes": model_bytes,
    }
    if adapter:
        doc["adapter"] = {"file": ADAPTER_FILE, "scale": scale}
    return doc


def base_sidecar(*, source: str, base_id: str = "") -> dict:
    if not source:
        raise ValueError("say where the base came from (--source)")
    doc = {"source": source}
    if base_id:
        doc["base"] = base_id
    return doc


def count_samples(dataset: Path) -> int:
    if not dataset.is_file():
        return 0
    return sum(1 for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("model", help="provenance.json of a trained model")
    m.add_argument("--id", required=True)
    m.add_argument("--display", required=True)
    m.add_argument("--gguf", required=True, type=Path,
                   help="the trained GGUF, or the adapter GGUF with --adapter (for its size)")
    m.add_argument("--method", required=True, help="lora_merged, partial_ft, ...")
    m.add_argument("--base-source", required=True, help="where the base came from")
    m.add_argument("--base-id", default="", help="catalogue id of the base, if it is one")
    m.add_argument("--base-file", default="", help="the base file the job read")
    m.add_argument("--dataset", type=Path, help="count its non-empty lines as samples")
    m.add_argument("--adapter", action="store_true",
                   help=f"a LoRA adapter ({ADAPTER_FILE}) applied at load to --base-id")
    m.add_argument("--scale", type=float, default=1.0, help="adapter scale (with --adapter)")
    m.add_argument("--out", required=True, type=Path, help="directory for provenance.json")
    b = sub.add_parser("base", help="sidecar of an uploaded base (base-f16.json)")
    b.add_argument("--source", required=True)
    b.add_argument("--base-id", default="")
    b.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "model":
            size = args.gguf.stat().st_size if args.gguf.is_file() else 0
            doc = provenance(
                model_id=args.id,
                display=args.display,
                model_bytes=size,
                method=args.method,
                base_source=args.base_source,
                base_id=args.base_id,
                base_file=args.base_file,
                samples=count_samples(args.dataset) if args.dataset else 0,
                adapter=args.adapter,
                scale=args.scale,
            )
            args.out.mkdir(parents=True, exist_ok=True)
            target = args.out / "provenance.json"
        else:
            doc = base_sidecar(source=args.source, base_id=args.base_id)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            target = args.out
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    target.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {target}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
