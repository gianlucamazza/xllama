# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Check the published greedy IDs or regenerate the comparison from raw logits."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "2026-12-31-moe-turns-series-s/linux-8b.json"
FIELDS = ["turn", "step", "linux_id", "xbox_id", "max_abs", "rmse"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_receipt(profile, reference):
    lines = (HERE / f"{profile}.txt").read_text(encoding="ascii").splitlines()
    require(len(lines) == 5 and lines[0].startswith(f"PASS profile={profile} "), profile)
    info = dict(item.split("=") for item in lines[0].split()[1:])
    require(info["vocab"] == "128000" and info["eog"] == "2", profile)
    require(("stop_submitted" in info) == profile.startswith("trace-"), profile)
    require(info["bytes"] == "5155564768", profile)
    slots = profile.rsplit("-", 1)[1]
    require(info["cache_bytes"] == {"2": "6024543", "512": "1541430543"}[slots], profile)
    turns = []
    for i, record in enumerate(reference, 1):
        p, *prompt = lines[2 * i - 1].split()
        g, *ids = lines[2 * i].split()
        require(p == f"prompt{i}" and list(map(int, prompt)) == record["prompt"], profile)
        require(g == f"generated{i}" and len(ids) == int(info[f"turn{i}_tokens"]), profile)
        turns.append(list(map(int, ids)))
        require(all(0 <= token < 128000 for token in turns[-1]), profile)
        require(turns[-1][-4:] == [124902, 207, 31, 124900], profile)
    return turns


def render(paths, positions):
    import numpy as np

    hashes = json.loads((HERE / "sha256.json").read_text(encoding="ascii"))
    matrices = []
    for name, path in zip(("linux_replay", "series_s"), paths):
        require(path.stat().st_size == len(positions) * 128000 * 4, path)
        with path.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == hashes[name], path)
        matrices.append(np.memmap(path, dtype="<f4", mode="r").reshape(-1, 128000))
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(FIELDS)
    for (turn, step, token), left, right in zip(positions, *matrices, strict=True):
        require(np.isfinite(left).all() and np.isfinite(right).all(), step)
        require(right.argmax() == token, step)
        if (turn, step) == (2, 90):
            for row, expected in ((left, (46.269581, 46.226677)),
                                  (right, (46.679588, 46.803703))):
                require(set(np.argsort(row)[-2:]) == {440, 1672}, "leading pair")
                require(tuple(round(float(row[i]), 6) for i in (440, 1672)) == expected,
                        "reported logits")
        diff = left.astype(np.float64) - right
        writer.writerow([turn, step, left.argmax(), token, f"{np.abs(diff).max():.8g}",
                         f"{np.sqrt(np.mean(diff ** 2)):.8g}"])
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", nargs=2, type=Path, metavar=("LINUX_REPLAY", "XBOX"))
    args = parser.parse_args()
    reference = json.loads(REFERENCE.read_text(encoding="ascii"))
    require(len(reference) == 2, "reference")
    runs = [load_receipt(f"{mode}-8b-{slots}", reference)
            for mode in ("trace", "control") for slots in (2, 512)]
    require(all(run == runs[0] for run in runs), "Xbox sequences differ")
    require([len(turn) for turn in runs[0]] == [97, 148], "lengths")
    positions = [(i, j, token) for i, turn in enumerate(runs[0], 1)
                 for j, token in enumerate(turn, 1)]
    table = (HERE / "replay.csv").read_text(encoding="ascii")
    if args.raw:
        require(render(args.raw, positions) == table, "raw replay mismatch")
    rows = csv.DictReader(io.StringIO(table))
    require(rows.fieldnames == FIELDS, "columns")
    mismatches = []
    for (i, j, token), row in zip(positions, rows, strict=True):
        require([int(row[k]) for k in FIELDS[:2]] == [i, j], "row order")
        require(int(row["xbox_id"]) == token, "Xbox ID")
        maximum, rms = float(row["max_abs"]), float(row["rmse"])
        require(math.isfinite(maximum) and 0 <= rms <= maximum, "error metrics")
        linux_id = int(row["linux_id"])
        if not mismatches:
            require(linux_id == reference[i - 1]["generated"][j - 1], "shared prefix")
        if linux_id != token:
            mismatches.append((i, j, linux_id, token))
    require(mismatches == [(2, 90, 440, 1672)], "unexpected disagreement")
    print(f"{len(positions)} rows checked, one mismatch at turn 2 step 90")


if __name__ == "__main__":
    main()
