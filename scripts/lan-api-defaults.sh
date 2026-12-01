#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
#
# Sourced by the LAN harnesses. Sets, from the core headers via
# scripts/lan_api_defaults.py (the only parser):
#   XLLAMA_DEFAULT_API_PORT     kDefaultApiPort (include/xllama/api_port.h)
#   XLLAMA_CLIENT_GONE_LIMIT_S  kClientGoneRecoveryLimit (include/xllama/sse.h)
#   XLLAMA_NON_CHAT_ROLES       the roles role_is_chat excludes, space-separated
#                               (include/xllama/routing_policy.h)
#   API_PORT                    the caller's API_PORT, else the default
# Fails the sourcing script when the headers cannot be read.

lan_api_defaults_load() {
	local dir out key value
	dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
	out=$(python3 "${dir}/lan_api_defaults.py") || return 1
	while IFS='=' read -r key value; do
		case "$key" in
		XLLAMA_DEFAULT_API_PORT) XLLAMA_DEFAULT_API_PORT="$value" ;;
		XLLAMA_CLIENT_GONE_LIMIT_S) XLLAMA_CLIENT_GONE_LIMIT_S="$value" ;;
		XLLAMA_NON_CHAT_ROLES) XLLAMA_NON_CHAT_ROLES="$value" ;;
		esac
	done <<<"$out"
	if ! [[ "${XLLAMA_DEFAULT_API_PORT:-}" =~ ^[0-9]+$ ]] ||
		! [[ "${XLLAMA_CLIENT_GONE_LIMIT_S:-}" =~ ^[0-9]+$ ]] ||
		[[ -z "${XLLAMA_NON_CHAT_ROLES:-}" ]]; then
		echo "Error: could not read the LAN API defaults from the headers" >&2
		return 1
	fi
	API_PORT="${API_PORT:-$XLLAMA_DEFAULT_API_PORT}"
	if ! [[ "$API_PORT" =~ ^[0-9]+$ ]]; then
		echo "Error: API_PORT=${API_PORT} is not a port" >&2
		return 1
	fi
	export XLLAMA_DEFAULT_API_PORT XLLAMA_CLIENT_GONE_LIMIT_S XLLAMA_NON_CHAT_ROLES API_PORT
}

lan_api_defaults_load || exit 1
