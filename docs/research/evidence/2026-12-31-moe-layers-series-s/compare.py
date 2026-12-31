# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Compare the manual 8B first-prefill traces using the same fixed input."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(path):
    with path.open("rb") as f:
        while header := f.readline(512):
            name, op, kind, *shape = header.decode("ascii").split()
            shape = tuple(map(int, shape))
            size = math.prod(shape)
            require(len(shape) == 4 and min(shape) > 0 and size <= 512000, name)
            dtype = {"f32": "<f4", "i32": "<i4"}[kind]
            values = np.fromfile(f, dtype=dtype, count=size)
            require(len(values) == size and np.isfinite(values).all(), name)
            yield (name, op, kind, shape), values.reshape(-1, shape[0])


def table(*rows):
    data = io.StringIO()
    writer = csv.writer(data, lineterminator="\n")
    writer.writerows(rows)
    return data.getvalue()


def compare(left, right):
    tensors = [["index", "name", "op", "values", "different", "max_abs", "rmse"]]
    routes = [["layer", "token", "linux", "candidate", "change", "linux_gap", "candidate_gap"]]
    scores = {}
    blocks = []
    routers = []
    for index, ((key, a), (other, b)) in enumerate(zip(records(left), records(right), strict=True)):
        require(key == other, (key, other))
        name, op, kind, shape = key
        if name.startswith("l_out-"):
            blocks.append(int(name.split("-")[-1]))
        if name.startswith("ffn_moe_probs_biased-"):
            scores[int(name.split("-")[-1])] = (a, b)
        if op != "ARGSORT":
            require(kind == "f32", name)
            delta = a.astype(np.float64) - b
            tensors.append([index, name, op, a.size, np.count_nonzero(delta),
                            f"{np.max(np.abs(delta)):.9g}", f"{np.sqrt(np.mean(delta**2)):.9g}"])
            continue
        layer = int(name.split("-")[-1])
        routers.append(layer)
        require(kind == "i32" and shape == (32, 1 if layer == 23 else 17, 1, 1), name)
        gaps = []
        for ids, weights in zip((a, b), scores.pop(layer), strict=True):
            require(ids.shape == weights.shape and (np.sort(ids) == np.arange(32)).all(), name)
            ranked = np.take_along_axis(weights, ids, axis=1)
            require((np.diff(ranked, axis=1) <= 0).all(), name)
            gaps.append(ranked[:, 3] - ranked[:, 4])
        for token, (x, y) in enumerate(zip(a[:, :4], b[:, :4], strict=True)):
            change = "same" if np.array_equal(x, y) else "order" if set(x) == set(y) else "set"
            routes.append([layer, 16 if layer == 23 else token, " ".join(map(str, x)),
                           " ".join(map(str, y)), change, *(f"{g[token]:.9g}" for g in gaps)])
    require(blocks == list(range(24)) and routers == list(range(2, 24)) and not scores, "coverage")
    require(len(routes) == 359 and tensors[-1][1:4] == ["result_output", "MUL_MAT", 128000],
            "last row")
    return table(*tensors), table(*routes)


def matrix_row(label, activations, routes):
    records_out = list(csv.DictReader(activations.splitlines()))
    first = next(d for d in records_out if d["different"] != "0")
    return [label, first["index"], first["name"], routes.count(",order,"),
            routes.count(",set,"), routes.count(",same,"),
            records_out[-1]["max_abs"], records_out[-1]["rmse"]]


def turns(linux, xbox, receipt):
    lines = receipt.read_text().splitlines()
    ids = [list(map(int, lines[i].split()[1:])) for i in (2, 4)]
    require(list(map(len, ids)) == [97, 148], "turn lengths")
    rows = [["turn", "step", "id", "max_abs", "rmse"]]
    arrays = []
    for path in (linux, xbox):
        require(path.stat().st_size == 245 * 128000 * 4, path)
        arrays.append(np.memmap(path, dtype="<f4", mode="r").reshape(-1, 128000))
    for turn, tokens in enumerate(ids, 1):
        for step, token in enumerate(tokens, 1):
            a, b = (arr[len(rows) - 1] for arr in arrays)
            require(np.isfinite(a).all() and np.isfinite(b).all(), "non-finite row")
            require(a.argmax() == b.argmax() == token, (turn, step))
            delta = a.astype(np.float64) - b
            rows.append([turn, step, token, f"{np.max(np.abs(delta)):.9g}",
                         f"{np.sqrt(np.mean(delta**2)):.9g}"])
    return table(*rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("linux", type=Path)
    parser.add_argument("xbox", type=Path)
    parser.add_argument("--gcc-default", type=Path)
    parser.add_argument("--matrix", type=Path, nargs=3,
                        metavar=("NO_LLAMAFILE", "SEPARATE", "BOTH"))
    parser.add_argument("--turns", type=Path, nargs=2, metavar=("BOTH_F32", "XBOX_F32"))
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    hashes = json.loads((here / "sha256.json").read_text())

    def check(name, path):
        require(digest(path) == hashes[name], name)
        return path

    def check_pair(prefix, results):
        for name, result in zip(("activations", "routes"), results, strict=True):
            require((here / f"{prefix}{name}.csv").read_text() == result, name)

    base = compare(check("linux", args.linux), check("xbox", args.xbox))
    check_pair("", base)
    if args.gcc_default:
        check_pair("gcc-", compare(args.linux, check("gcc_default", args.gcc_default)))
    if args.matrix:
        rows = [["linux_arm", "first_different_record", "first_different_name", "reordered",
                 "changed_set", "same_order", "max_abs_logits", "rmse_logits"],
                matrix_row("linux", *base)]
        for label, path in zip(("no_llamafile", "separate", "both"), args.matrix, strict=True):
            results = compare(check(label, path), args.xbox)
            rows.append(matrix_row(label, *results))
            if label == "both":
                check_pair("matched-", results)
        require(table(*rows) == (here / "matrix.csv").read_text(), "matrix")
    if args.turns:
        receipt = here.parent / "2026-12-31-moe-prefix-series-s/trace-8b-512.txt"
        result = turns(check("both_turns", args.turns[0]), check("xbox_turns", args.turns[1]), receipt)
        require(result == (here / "turns.csv").read_text(), "turns")
    print("All requested comparisons verified")


if __name__ == "__main__":
    main()
