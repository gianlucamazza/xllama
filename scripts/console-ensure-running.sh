#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
#
# console-ensure-running.sh — leave the console app running and, with the LAN
# API on, answering /health: the step before telling the console queue "done".
# A headless probe that is still exiting is waited for first
# (console_app_ensure_running in scripts/console-app-state.sh).
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/console-ensure-running.sh
set -euo pipefail
: "${XBOX_IP:?source ~/.config/xllama/xbox-env}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY="${SCRIPT_DIR}/deploy.sh"
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/console-app-state.sh"
PFN=$("$DEPLOY" pfn 2>/dev/null)
console_app_ensure_running "$DEPLOY" "$PFN"
echo "running: ${PFN}"
