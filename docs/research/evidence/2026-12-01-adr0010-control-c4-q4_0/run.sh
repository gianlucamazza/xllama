#!/usr/bin/env bash
# E3 / #778 part 1 on the Series S: one GPU arm with the rebuilt four-column Q4_0 kernel,
# judged by identity against the 2026-11-30 single-column hashes. Start only after the
# merger's "go". Leaves no knob behind (the arm driver deletes it) and checks /health.
#
# Environment:
#   CONSOLE_ARM  required: the console-arm driver used by the earlier ADR 0010 controls.
#                It is not part of this repository.
#   XLLAMA_REPO  optional: the xllama checkout; default, the repository holding this script.
#   XBOX_ENV     optional: the console credentials file; default ~/.config/xllama/xbox-env
#                (docs/install-release.md).
#   CTL_DIR      optional: where the run writes; default, this script's directory.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=${CTL_DIR:-$HERE}
REPO=${XLLAMA_REPO:-$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null || true)}
if [ -z "$REPO" ] || [ ! -x "$REPO/scripts/deploy.sh" ]; then
    echo "run.sh: no xllama checkout found; set XLLAMA_REPO (scripts/deploy.sh missing)" >&2
    exit 2
fi
if [ -z "${CONSOLE_ARM:-}" ] || [ ! -x "$CONSOLE_ARM" ]; then
    echo "run.sh: set CONSOLE_ARM to the executable console-arm driver of the earlier ADR 0010 controls" >&2
    exit 2
fi
XBOX_ENV=${XBOX_ENV:-$HOME/.config/xllama/xbox-env}
if [ ! -r "$XBOX_ENV" ]; then
    echo "run.sh: console credentials file not readable: $XBOX_ENV (set XBOX_ENV)" >&2
    exit 2
fi
# verify.py reads $D/console-gpu-c4: a directory left by an earlier run would be judged
# as this run's output, so refuse to start over it.
if [ -e "$D/console-gpu-c4" ]; then
    echo "run.sh: $D/console-gpu-c4 already exists; move it away before a new run" >&2
    exit 2
fi
cd "$REPO" || exit 2
set -a
# shellcheck source=/dev/null
source "$XBOX_ENV"
set +a

avail=$(free -g | awk '/^Mem:/{print $7}')
echo "host available: ${avail} GiB"
[ "${avail:-0}" -ge 4 ] || { echo "less than 4 GiB available on the host; not starting"; exit 2; }

./scripts/deploy.sh pfn 2>/dev/null | tail -1 > "$D/package.txt"
echo "package: $(cat "$D/package.txt")"
date -u +"start %FT%TZ" | tee "$D/times.txt"

CTL_DIR="$D" CTL_MODEL=lfm25-1.2b-instruct CTL_KNOB="d3d12-prefill-columns.txt=4" \
    "$CONSOLE_ARM" gpu-c4 99 dist t01 t02 t03 t04 t05 t06 t07 t08 \
    t09 t10 t11 t12 t13 t14 t15 t16 2>&1 | tee "$D/run.log"
arm_rc=${PIPESTATUS[0]}
date -u +"end %FT%TZ" | tee -a "$D/times.txt"

# The arm driver restarts the app; give it time, then confirm it serves.
for i in $(seq 1 24); do
    if curl -sf --max-time 5 "http://${XBOX_IP}:11434/health" > "$D/health.json"; then
        echo "health OK after ~$((i * 5)) s"; break
    fi
    python3 -c 'import time; time.sleep(5)'
done
[ -s "$D/health.json" ] || echo "WARNING: /health did not answer; check the app before reporting done"

if [ "$arm_rc" -ne 0 ]; then
    echo "run.sh: the control arm failed (exit $arm_rc); not verifying" >&2
    exit 1
fi
python3 "$HERE/verify.py" "$D"
