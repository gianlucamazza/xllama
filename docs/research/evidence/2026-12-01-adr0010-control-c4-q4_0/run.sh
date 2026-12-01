#!/usr/bin/env bash
# E3 / #778 part 1 on the Series S: one GPU arm with the rebuilt four-column Q4_0 kernel,
# judged by identity against the 2026-11-30 single-column hashes. Start only after the
# merger's "go". Leaves no knob behind (console-arm.sh deletes it) and checks /health.
set -uo pipefail
D=${CTL_DIR:-$(cd "$(dirname "$0")" && pwd)}
REPO=/srv/data/@projects/github/gianlucamazza/xllama
cd "$REPO" || exit 1
set -a; source ~/.config/xllama/xbox-env; set +a

avail=$(free -g | awk '/^Mem:/{print $7}')
echo "host available: ${avail} GiB"
[ "${avail:-0}" -ge 4 ] || { echo "less than 4 GiB available on the host; not starting"; exit 2; }

./scripts/deploy.sh pfn 2>/dev/null | tail -1 > "$D/package.txt"
echo "package: $(cat "$D/package.txt")"
date -u +"start %FT%TZ" | tee "$D/times.txt"

CTL_DIR="$D" CTL_MODEL=lfm25-1.2b-instruct CTL_KNOB="d3d12-prefill-columns.txt=4" \
    ~/.cache/xllama-tools/console-arm.sh gpu-c4 99 dist t01 t02 t03 t04 t05 t06 t07 t08 \
    t09 t10 t11 t12 t13 t14 t15 t16 2>&1 | tee "$D/run.log"
date -u +"end %FT%TZ" | tee -a "$D/times.txt"

# console-arm.sh restarts the app; give it time, then confirm it serves.
for i in $(seq 1 24); do
    if curl -sf --max-time 5 "http://${XBOX_IP}:11434/health" > "$D/health.json"; then
        echo "health OK after ~$((i * 5)) s"; break
    fi
    python3 -c 'import time; time.sleep(5)'
done
[ -s "$D/health.json" ] || echo "WARNING: /health did not answer; check the app before reporting done"

python3 "$D/verify.py" "$D"
