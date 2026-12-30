# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Plot the recorded logical reads and sampled app usage in MiB."""

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(model, slots):
    receipt = (HERE / f"{model}-{slots}.txt").read_text()
    prefix, tokens = receipt.split(" tokens= ")
    status, profile, *fields = prefix.split()
    if status != "PASS" or profile != f"profile=cpu-{model}-{slots}":
        raise ValueError(f"Unexpected receipt for {model} at {slots} slots")
    return dict(item.split("=") for item in fields), tokens.split()


def chart():
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 930 296" role="img" aria-labelledby="title">',
           '<title id="title">Series S CPU expert streaming by cache size, one run per profile</title>',
           '<rect width="930" height="296" rx="12" fill="#f7fafc"/>',
           '<g fill="#183249" font-family="DejaVu Sans, sans-serif" font-size="15">']

    def label(x, y, text, size=15, weight=400):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{text}</text>')

    label(22, 36, "Xbox Series S  /  CPU expert streaming", 22, 700)
    label(22, 66, "LFM2.5 Q4_K_M   ·   code-en   ·   three generated tokens   ·   one run per profile")
    label(22, 106, "Model", 16, 700)
    label(112, 106, "Slots", 16, 700)
    for x, name in [(182, "Logical reads (MiB)"), (566, "Sampled app usage (MiB)")]:
        label(x, 106, name, 16, 700)
        out.append(f'<path d="M{x} 118v151" stroke="#bbc9d7"/>')
    for i, model in enumerate(["8b", "24b"]):
        y = 124 + i * 80
        label(22, y + 34, model.upper(), 16, 700)
        reference = None
        for j, slots in enumerate([2, 512]):
            row, tokens = read(model, slots)
            if len(tokens) != 3 or (reference is not None and reference != tokens):
                raise ValueError(f"Inconsistent tokens for {model}")
            reference = tokens
            top = y + 34 * j
            label(112, top + 16, slots)
            color = ["#1555a0", "#00796c"][j]
            for x, field, limit in [(182, "logical_bytes", 10000), (566, "sampled_usage", 2400)]:
                value = int(row[field]) / 2**20
                if not 0 < value <= limit:
                    raise ValueError(f"Check axis for {field}")
                width = 300 * value / limit
                out.append(f'<rect x="{x}" y="{top}" width="{width:.2f}" height="21" fill="{color}"/>')
                label(round(x + width + 8), top + 16, f"{value:.1f}", 14, 700)
    return "\n".join(out + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    target = HERE / "cache.svg"
    if parser.parse_args().check:
        if target.read_text(encoding="utf-8") != chart():
            raise SystemExit("Regenerate cache.svg with chart.py")
    else:
        target.write_text(chart(), encoding="utf-8")
