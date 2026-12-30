# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Plot full-file verification time from the three local Reader receipts."""

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = [('350m', '350M', 'QAD Q4_0'), ('8b', '8B-A1B', 'Q4_K_M'), ('24b', '24B-A2B', 'Q4_K_M')]


def chart():
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 364" role="img" aria-labelledby="title">',
             '<title id="title">Series S full-file SHA-256 time in seconds, one run per file</title>',
             '<rect width="840" height="364" rx="12" fill="#f7fafc"/>',
             '<g font-family="DejaVu Sans, sans-serif" fill="#183249" font-size="15">']
    def label(x, y, text, size=15, weight=400):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{text}</text>')

    label(24, 35, 'Xbox Series S  /  Full-file SHA-256 time', 22, 700)
    label(24, 62, 'LFM2.5   ·   seconds per pass   ·   one run per file')
    colors = ['#1555a0', '#00796c']
    for x, color, name in zip([513, 663], colors, ['First open', 'Reopen']):
        parts.append(f'<rect x="{x}" y="48" width="18" height="14" fill="{color}"/>')
        label(x + 25, 61, name)
    for t in range(0, 17, 4):
        x = 186 + t * 36
        parts.append(f'<path d="M{x} 87v230" stroke="#cad6df"/>')
        label(x - 5, 343, str(t))
    for i, (profile, model, quant) in enumerate(FILES):
        status, *fields = (HERE / f'{profile}.txt').read_text().split()
        row = dict(field.split('=', 1) for field in fields)
        if status != 'PASS' or row['profile'] != profile:
            raise ValueError(f'Unexpected receipt for {profile}')
        y = 98 + 80 * i
        label(24, y + 17, model, 17, 700)
        label(24, y + 42, f"{quant} · {int(row['bytes']) / 1e9:.2f} GB", 13)
        for j, field in enumerate(['hash_ns', 'rehash_ns']):
            seconds = int(row[field]) / 1e9
            if not 0 < seconds <= 16:
                raise ValueError(f'Check axis limits for {profile}')
            width = 36 * seconds
            top = y + 26 * j
            parts.append(f'<rect x="186" y="{top}" width="{width:.2f}" height="19" fill="{colors[j]}"/>')
            label(f'{194 + width:.2f}', top + 15, f'{seconds:.2f}', 15, 700)
    return '\n'.join(parts + ['</g>', '</svg>', ''])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    target = HERE / 'sha256.svg'
    if parser.parse_args().check:
        if target.read_text(encoding='utf-8') != chart():
            raise SystemExit('Regenerate sha256.svg with chart.py')
    else:
        target.write_text(chart(), encoding='utf-8')
