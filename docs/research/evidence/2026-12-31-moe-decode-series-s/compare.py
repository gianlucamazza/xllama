# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Compare the manual 8B decode traces. Requires NumPy."""

import argparse
import csv
import math
from pathlib import Path
import sys

import numpy as np


def records(path):
    with Path(path).open("rb") as source:
        while header := source.readline(512):
            name, op, kind, *dims = header.decode("ascii").split()
            shape = tuple(map(int, dims))
            count = math.prod(shape)
            if len(shape) != 4 or min(shape) < 1 or count > 512000:
                raise ValueError(header)
            data = np.fromfile(source, dtype={"f32": "<f4", "i32": "<i4"}[kind], count=count)
            if data.size != count or not np.isfinite(data).all():
                raise ValueError(name)
            yield (name, op, kind, shape), data


def compare(host, console, steps=10):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["step", "index", "name", "op", "elements", "bitwise_different_elements",
                     "max_abs", "linux_top4", "xbox_top4"])
    outputs = routers = index = 0
    for meta_a, meta_b in zip(records(host), records(console), strict=True):
        (key, a), (other, b) = meta_a, meta_b
        if key != other:
            raise ValueError((key, other))
        name, op, kind, _ = key
        index += 1
        changed = np.count_nonzero(a.view("<u4") != b.view("<u4"))
        top = ["", ""]
        if op == "ARGSORT":
            if kind != "i32" or name != f"ffn_moe_argsort-{routers + 2}":
                raise ValueError(key)
            for i, ids in enumerate((a, b)):
                if not np.array_equal(np.sort(ids), np.arange(32)):
                    raise ValueError(ids)
                top[i] = " ".join(map(str, ids[:4]))
            routers += 1
        if changed or op == "ARGSORT" or name == "result_output":
            delta = np.max(np.abs(a.astype(np.float64) - b)) if kind == "f32" else ""
            writer.writerow([outputs + 1, index, name, op, a.size, changed, delta, *top])
        if name == "result_output":
            if (index, routers) != ((1, 0) if outputs < steps - 2 else (740, 22)):
                raise ValueError((index, routers))
            if kind != "f32" or a.size != 128000:
                raise ValueError(key)
            outputs += 1
            index = routers = 0
    if outputs != steps or index:
        raise ValueError((outputs, index))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("console")
    parser.add_argument("--steps", type=int, choices=(10, 58), default=10)
    args = parser.parse_args()
    compare(args.host, args.console, args.steps)
