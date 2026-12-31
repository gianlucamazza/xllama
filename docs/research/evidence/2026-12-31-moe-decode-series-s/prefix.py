# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Compare the wider exponential control only while both inputs agree."""

import csv
import sys
from pathlib import Path

import numpy as np


def compare(host, console):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["turn", "step", "linux_id", "xbox_id", "bitwise_different_elements", "max_abs"])
    with Path(host).open("rb") as left, Path(console).open("rb") as right:
        for turn, count in enumerate((97, 148), 1):
            for step in range(1, count + 1):
                a, b = (np.fromfile(f, dtype="<f4", count=128000) for f in (left, right))
                for row in (a, b):
                    if row.size != 128000 or not np.isfinite(row).all():
                        raise ValueError((turn, step))
                changed = np.count_nonzero(a.view("<u4") != b.view("<u4"))
                error = np.max(np.abs(a.astype(np.float64) - b))
                writer.writerow([turn, step, a.argmax(), b.argmax(), changed, error])
                if a.argmax() != b.argmax():
                    return


if __name__ == "__main__":
    compare(*sys.argv[1:])
