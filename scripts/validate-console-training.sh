#!/usr/bin/env bash
# validate-console-training.sh — console validation for the training pillar.
#
# Modes:
#   serve   — upload a merged finetuned GGUF + manifest override, chat marker
#             (works on any unified MSIX with GGUF chat; no runtime LoRA needed)
#   rate    — after a chat turn, autopilot `rate` writes training/samples.jsonl
#             (requires MSIX with preference-capture / rate op)
#   lora-rt — a LoRA adapter as a trained model: trained\<id>\adapter.gguf
#             on its downloaded catalogue base (#1076)
#   device-train — Lane B: full in-process training ON the console
#             (requires llamacpp/unified MSIX with XLLAMA_DEVICE_TRAIN)
#   inapp-train — Phase 11: the in-app flow through autopilot (rate a reply,
#             `start_train`, publish the run's own trained model), on this
#             run's one sample
#             (requires llamacpp/unified MSIX with XLLAMA_DEVICE_TRAIN)
#   inapp-train-cancel — the same flow stopped mid-training (the autopilot
#             start_train timeout asks for the stop Cancel asks for); PASS when
#             the run ends as cancelled and nothing was published
#   serve-stale / rate-stale — negative controls (audit F04): the current run
#             is made to fail (base model, no rate op) while history may hold
#             successes; PASS only when the gate reports that FAIL
#   all     — serve only by default; rate/lora-rt if XLLAMA_TRAIN_FULL=1
#
# Every chat gate pins its starting settings (system prompt, greedy sampling)
# and only counts chats or samples this run created. XLLAMA_EXPECTED_PFN, when
# set, must match the installed package before anything is uploaded.
#
# A chat gate never lets the app pick a chat id (#1097): it journals an empty
# conversation with new_temp_chat (console-temp-chats.sh) and opens it with
# load_chat, and the exit handler removes every journaled chat. When that
# removal cannot be verified the run fails and prints the retry:
#   XLLAMA_CHAT_JOURNAL=<printed path> ./scripts/validate-console.sh cleanup
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/validate-console-training.sh serve
#   XLLAMA_TRAIN_FULL=1 ./scripts/validate-console-training.sh all
#
# Evidence JSON/log dumps redact absolute console paths by default
# (scripts/redact_recorded_path.py). Set XLLAMA_RECORD_FULL_PATHS=1 to keep them.
#
# Artifacts (prefer Q4 for upload size):
#   training/out/smollm2-360m-marker/merged-Q4_K_M.gguf  OR merged-f16.gguf
#   training/out/qwen25-coder-0.5b-marker/adapter-lora.gguf (lora-rt only)
set -euo pipefail

: "${XBOX_IP:?XBOX_IP not set — run: source ~/.config/xllama/xbox-env}"
: "${XBOX_USER:?XBOX_USER not set}"
: "${XBOX_PASS:?XBOX_PASS not set}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/wdp-curl-auth.sh"
BASE_URL="$(wdp_base_url)"
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/wdp-file-upload.sh"
wdp_setup_curl_auth
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# Do NOT source validate-console.sh — it is a CLI with a bottom switch that
# would re-enter/exit. Helpers below are inlined.
DEPLOY="${SCRIPT_DIR}/deploy.sh"
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/console-app-state.sh"

CSRF_TOKEN=$(curl "${CURL_AUTH[@]}" "${BASE_URL}/" -o /dev/null -D - 2>/dev/null |
	sed -n 's/.*[Cc][Ss][Rr][Ff]-[Tt]oken=\([^;[:space:]]*\).*/\1/p' |
	tr -d '\r' | head -n1)
[[ -z "$CSRF_TOKEN" ]] && echo "Warning: no CSRF token — POST/DELETE will fail with 403" >&2

PFN=$("${DEPLOY}" pfn 2>/dev/null)
[[ -z "$PFN" ]] && {
	echo "Error: xllama not found — deploy it first" >&2
	exit 1
}
# F04: a trial must never measure (or write into) a different installed
# package. Checked before any upload, so a mismatch leaves the console as is.
if [[ -n "${XLLAMA_EXPECTED_PFN:-}" && "$PFN" != "$XLLAMA_EXPECTED_PFN" ]]; then
	echo "Error: installed package $PFN differs from expected $XLLAMA_EXPECTED_PFN" >&2
	exit 1
fi

TMPDIR_LOCAL=$(mktemp -d)
PRESERVE_TMPDIR=0
SETTINGS_SAVED="${TMPDIR_LOCAL}/settings-saved.json"
REDACT=(python3 "${REPO_ROOT}/scripts/redact_recorded_path.py")
if [[ "${XLLAMA_RECORD_FULL_PATHS:-0}" == "1" ]]; then
	REDACT+=(--full-paths)
fi

redact_text() {
	"${REDACT[@]}" --text
}

redact_json_file() {
	local file="$1"
	"${REDACT[@]}" --json "$file"
}
# shellcheck source=scripts/console-run-log.sh
source "${SCRIPT_DIR}/console-run-log.sh"
# shellcheck source=scripts/console-temp-chats.sh
source "${SCRIPT_DIR}/console-temp-chats.sh"
# shellcheck source=scripts/console-localstate-restore.sh
source "${SCRIPT_DIR}/console-localstate-restore.sh"

# shellcheck disable=SC2329 # invoked from the EXIT trap
training_exit() {
	local rc="$1" keep_journal=0
	trap - EXIT
	# This run's chats first: the cleanup stops the app, and device-train's
	# restore below may start it again.
	if ! cleanup_temp_chats_or_retain; then
		rc=1
		keep_journal=1
	fi
	# The owner's files a mode set aside (rate: training\samples.jsonl, #1112).
	# The copies are in TMPDIR_LOCAL, so a failed restore keeps it.
	if ! localstate_restore; then
		rc=1
		keep_journal=1
	fi
	# device-train: an exit the mode did not see (a signal, set -e) restores too.
	# Before the temporary directory goes: the saved copies are in it.
	if declare -F device_train_restore >/dev/null 2>&1; then
		device_train_restore || rc=1
	fi
	if ((PRESERVE_TMPDIR)); then
		echo "  FAIL: settings.json restore incomplete; saved copy retained at ${SETTINGS_SAVED}" >&2
		rc=1
	elif ((!keep_journal)); then
		rm -rf "$TMPDIR_LOCAL"
	fi
	# console tests extract this function without sourcing wdp-curl-auth.sh
	if declare -F wdp_curl_auth_cleanup >/dev/null 2>&1; then
		wdp_curl_auth_cleanup
	fi
	exit "$rc"
}
trap 'training_exit "$?"' EXIT

_curl_post_file() {
	local local_path="$1" path_param="$2" filename="${3:-}"
	wdp_upload_file_request \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=${path_param}" \
		"$local_path" "$filename"
}

upload_file() {
	local local_path="$1" remote_dir="${2:-}" remote_name="${3:-}"
	if [[ -n "$remote_dir" ]]; then
		"${DEPLOY}" mkdir-localstate "$PFN" "$remote_dir" >/dev/null
	fi
	local path_param="%5CLocalState"
	[[ -n "$remote_dir" ]] && path_param="%5CLocalState%5C${remote_dir//\\/%5C}"
	_curl_post_file "$local_path" "$path_param" "$remote_name"
}

fetch_file() {
	local remote_name="$1" dest="$2" remote_dir="${3:-}"
	local path_param="%5CLocalState"
	[[ -n "$remote_dir" ]] && path_param="%5CLocalState%5C${remote_dir//\\/%5C}"
	curl "${CURL_AUTH[@]}" -o "$dest" \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=${path_param}&filename=${remote_name}" \
		2>/dev/null || true
}

delete_file() {
	local remote_name="$1" remote_dir="${2:-}"
	local path_param="%5CLocalState"
	[[ -n "$remote_dir" ]] && path_param="%5CLocalState%5C${remote_dir//\\/%5C}"
	curl "${CURL_AUTH[@]}" -H "X-CSRF-Token:${CSRF_TOKEN}" -X DELETE \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=${path_param}&filename=${remote_name}" \
		>/dev/null 2>&1 || true
}

restart_app() {
	"${DEPLOY}" restart-app "$PFN" >/dev/null
}

wait_autopilot_done() {
	local timeout_s="${1:-900}" elapsed=0 out="${TMPDIR_LOCAL}/done.txt"
	echo "  Waiting for autopilot-done.txt (timeout ${timeout_s}s)..." >&2
	while ((elapsed < timeout_s)); do
		: >"$out"
		fetch_file "autopilot-done.txt" "$out"
		if grep -qE '^(ok|error:)' "$out" 2>/dev/null; then
			echo "  Done after ${elapsed}s." >&2
			cat "$out"
			return 0
		fi
		sleep 10
		((elapsed += 10))
	done
	echo "  Timeout waiting for autopilot-done.txt" >&2
	return 1
}

# A run's set_model / set_sampling / set_system_prompt persist in settings.json;
# without a restore the next gate, and the user, inherit them (a failed serve
# left the console relaunching a missing model for 600 s on every start).
stop_app() {
	# deploy.sh encodes the package parameter and rejects real portal errors.
	"${DEPLOY}" stop-app "$PFN" >&2 || return 1
	sleep 2
}

run_autopilot() {
	local timeout_s="${1:-900}" saved="${TMPDIR_LOCAL}/settings-saved.json" rc=0
	SETTINGS_SAVED="$saved"
	reset_run_log
	cat >"${TMPDIR_LOCAL}/autopilot.json"
	printf 'go' >"${TMPDIR_LOCAL}/autopilot.flag"
	: >"$saved"
	fetch_file "settings.json" "$saved"
	grep -q '"sampling"' "$saved" 2>/dev/null || : >"$saved" # portal error body = absent
	delete_file "autopilot-done.txt"
	stop_app || return 1
	# Keep the append-only log; do not race a deferred DELETE.
	snapshot_run_log || return 1
	upload_file "${TMPDIR_LOCAL}/autopilot.json" || return 1
	upload_file "${TMPDIR_LOCAL}/autopilot.flag" || return 1
	restart_app || return 1
	wait_autopilot_done "$timeout_s" || rc=1
	# Restore only after a verified stop; a live app can rewrite settings.json.
	if ! stop_app; then
		echo "  WARN: stop_app failed after autopilot; settings.json not restored" >&2
		echo "  WARN: saved settings retained at ${saved}" >&2
		PRESERVE_TMPDIR=1
		return 1
	fi
	if [[ -s "$saved" ]]; then
		upload_file "$saved" "" "settings.json" >&2 || {
			echo "  WARN: settings.json not restored; saved copy at ${saved}" >&2
			PRESERVE_TMPDIR=1
			return 1
		}
	else
		delete_file "settings.json"
	fi
	return $rc
}

# Lines of training\samples.jsonl into $1 (empty file when absent).
fetch_samples() {
	: >"$1"
	fetch_file "samples.jsonl" "$1" "training" 2>/dev/null || true
	# The portal answers a missing file with a JSON error body, not 404 bytes.
	grep -q '"label"' "$1" 2>/dev/null || : >"$1"
}

# 0 when LocalState\<dir> lists <name>, 1 when it does not, 2 when the portal
# gave no listing. A caller must not read 2 as "absent".
remote_has_entry() {
	local remote_dir="$1" name="$2" listing="${TMPDIR_LOCAL}/dir-list.json" code
	local path_param="%5CLocalState"
	[[ -n "$remote_dir" ]] && path_param+="%5C${remote_dir//\\/%5C}"
	: >"$listing"
	code=$(curl "${CURL_AUTH[@]}" -o "$listing" -w '%{http_code}' \
		"${BASE_URL}/api/filesystem/apps/files?knownfolderid=LocalAppData&packagefullname=${PFN}&path=${path_param}" \
		2>/dev/null) || return 2
	[[ "$code" == "200" ]] || return 2
	python3 -c '
import json, sys
try:
    items = json.load(open(sys.argv[1]))["Items"]
except Exception:
    raise SystemExit(2)
found = any((it.get("Name") or it.get("Id")) == sys.argv[2] for it in items)
raise SystemExit(0 if found else 1)
' "$listing" "$name"
}

# present | absent | unknown for LocalState\<parent>\<dir>\<name>. <parent> must
# exist (empty = LocalState itself); <dir> may be missing.
remote_file_state() {
	local parent="$1" dir="$2" name="$3" st=0 full="$2"
	[[ -n "$parent" ]] && full="${parent}\\${dir}"
	remote_has_entry "$parent" "$dir" || st=$?
	if ((st == 0)); then
		remote_has_entry "$full" "$name" || st=$?
	fi
	case "$st" in
	0) echo present ;;
	1) echo absent ;;
	*) echo unknown ;;
	esac
}

# Retention readings of a result.json against a limit in nats per token: prints
# them and fails when they are missing, not finite, or rose above the limit.
retention_evidence() {
	python3 -c '
import json, math, sys
try:
    result = json.load(open(sys.argv[1]))
    base = float(result["retention_loss_base"])
    trained = float(result["retention_loss_trained"])
except Exception as exc:
    print(f"  FAIL: result.json has no retention readings ({exc})")
    raise SystemExit(1)
limit = float(sys.argv[2])
rise = trained - base
print(f"  evidence: retention base={base:.4f} trained={trained:.4f} rise={rise:.4f} limit={limit}")
if not (math.isfinite(base) and math.isfinite(trained)) or base <= 0 or rise > limit:
    print("  FAIL: retention readings are not finite and positive, or rose above the limit")
    raise SystemExit(1)
' "$1" "$2"
}

# The settings every chat gate starts from (F04): the merged-marker trial failed
# under inherited settings and passed under these, so no gate inherits them.
PINNED_SETTINGS='{"op": "set_system_prompt", "text": "You are a helpful assistant."},
  {"op": "set_sampling", "temperature": 0, "top_p": 1, "top_k": 40, "repetition_penalty": 1.1, "n_predict": 24},'

OUT="${REPO_ROOT}/training/out/smollm2-360m-marker"
MERGED=""
for c in "${OUT}/merged-Q4_K_M.gguf" "${OUT}/merged-f16.gguf"; do
	[[ -f "$c" ]] && MERGED="$c" && break
done

prepare_merged_q4() {
	if [[ -f "${OUT}/merged-Q4_K_M.gguf" ]]; then
		return 0
	fi
	local f16="${OUT}/merged-f16.gguf"
	[[ -f "$f16" ]] || {
		echo "missing $f16 — run host training job first" >&2
		return 1
	}
	local qbin
	qbin=$(find "${REPO_ROOT}/build" -name llama-quantize -type f -perm -111 2>/dev/null | head -1)
	[[ -n "$qbin" ]] || {
		echo "llama-quantize not found" >&2
		return 1
	}
	echo "==> quantizing merged f16 → Q4_K_M (faster WDP upload)"
	"$qbin" "$f16" "${OUT}/merged-Q4_K_M.gguf" Q4_K_M
	MERGED="${OUT}/merged-Q4_K_M.gguf"
}

# Leave the console as serve found it: the trained model it uploaded goes.
# Runs on success, failure and a failed upload alike (F05; a full disk is how
# this surfaced). A trained model lives in LocalState\trained\<id>, apart from
# the downloads, so the operator's manifest.json is never touched.
serve_cleanup() {
	stop_app || return 1
	delete_file "model.gguf" "trained\\smollm2-lora-merged"
	delete_file "provenance.json" "trained\\smollm2-lora-merged"
	delete_file ".complete" "trained\\smollm2-lora-merged"
	echo "  cleanup: uploaded trained model removed"
}

validate_serve() {
	echo "=== Training serve: merged GGUF on console ==="
	prepare_merged_q4
	[[ -n "$MERGED" && -f "$MERGED" ]] || {
		echo "FAIL: no merged GGUF"
		return 1
	}
	echo "  artifact: $MERGED ($(du -h "$MERGED" | awk '{print $1}'))"
	local uploaded=0
	if [[ "${SKIP_UPLOAD:-0}" == "1" ]]; then
		echo "  SKIP_UPLOAD=1 (reuse the trained model on the device)"
	else
		# Its provenance: where the host job's base came from, as its sidecar says.
		local prov_dir="${TMPDIR_LOCAL}/serve-trained" base_source
		base_source="host marker job; its base-f16.json is missing"
		if [[ -f "$(dirname "$MERGED")/base-f16.json" ]]; then
			base_source=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' \
				"$(dirname "$MERGED")/base-f16.json")
		fi
		python3 "${REPO_ROOT}/training/host/trained_provenance.py" model \
			--id smollm2-lora-merged --display "SmolLM2 LoRA merged (training validation)" \
			--gguf "$MERGED" --method lora_merged --base-source "$base_source" \
			--out "$prov_dir" >/dev/null || {
			echo "FAIL: could not write the trained model's provenance"
			return 1
		}
		uploaded=1
		echo "  uploading the trained model to trained\\smollm2-lora-merged..."
		"${DEPLOY}" mkdir-localstate "$PFN" "trained" >/dev/null || true
		"${DEPLOY}" mkdir-localstate "$PFN" "trained\\smollm2-lora-merged" >/dev/null
		upload_file "$MERGED" "trained\\smollm2-lora-merged" "model.gguf" || {
			serve_cleanup
			return 1
		}
		upload_file "${prov_dir}/provenance.json" "trained\\smollm2-lora-merged" "provenance.json" || {
			serve_cleanup
			return 1
		}
		: >"${TMPDIR_LOCAL}/.complete"
		upload_file "${TMPDIR_LOCAL}/.complete" "trained\\smollm2-lora-merged" ".complete" || {
			serve_cleanup
			return 1
		}
	fi

	local serve_model="${SERVE_MODEL:-smollm2-lora-merged}" cid
	cid=$(new_temp_chat "ap-train-serve") || {
		[[ $uploaded -eq 1 ]] && serve_cleanup
		return 1
	}
	local marker ap_rc=0
	marker=$(
		run_autopilot 900 <<JSON
{"total_timeout_s": 600, "actions": [
  {"op": "set_model", "name": "${serve_model}"},
  ${PINNED_SETTINGS}
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "xllama secret", "timeout_s": 300},
  {"op": "quit"}
]}
JSON
	) || ap_rc=$?
	echo "  autopilot: ${marker}"
	local log verdict=0
	if [[ $ap_rc -ne 0 ]]; then
		echo "  FAIL: settings.json restore incomplete; saved copy retained" >&2
		verdict=1
	fi
	log=$(fetch_log) || {
		[[ $uploaded -eq 1 ]] && serve_cleanup
		return 1
	}
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot not ok"
		verdict=1
	}
	if grep -aq 'GGUF model loaded via llama.cpp' "$log"; then
		echo "  ok: GGUF session load"
	else
		echo "  FAIL: no GGUF load marker in log"
		verdict=1
	fi
	if grep -aq 'session generate: n=' "$log"; then
		echo "  ok: session generate completed"
	else
		echo "  FAIL: no session generate in log"
		verdict=1
	fi
	# Tokens land in chat JSON. Only the chat this run opened counts (F04): a
	# historical chat with the marker must not pass a run whose marker failed.
	local chat_f="${TMPDIR_LOCAL}/chat-${cid}.json"
	: >"$chat_f"
	fetch_file "${cid}.json" "$chat_f" "chats"
	if grep -aq 'xllama secret' "$chat_f" 2>/dev/null &&
		grep -aq 'XLLAMA-LORA-OK' "$chat_f" 2>/dev/null; then
		echo "  ok: marker XLLAMA-LORA-OK in chat ${cid}"
	else
		echo "  FAIL: no chat from this run with both 'xllama secret' and XLLAMA-LORA-OK"
		# this run's chat, for diagnosis
		python3 -c 'import json, sys
d = json.load(open(sys.argv[1]))
print([(m.get("role"), m.get("content", "")[:160]) for m in d.get("messages", [])])' \
			"$chat_f" >&2 || true
		verdict=1
	fi
	if [[ $uploaded -eq 1 ]]; then
		serve_cleanup || {
			echo "  FAIL: cleanup incomplete; model.gguf, provenance.json and .complete may remain in trained\\smollm2-lora-merged" >&2
			verdict=1
		}
	fi
	[[ $verdict -eq 0 ]] && echo "Training serve: PASS" || echo "Training serve: FAIL"
	return $verdict
}

validate_rate() {
	echo "=== Preference capture (autopilot rate) ==="
	# The like this run writes is test data: the owner's samples.jsonl goes back
	# as it was on exit, or the next personalisation trains on it (#1112).
	localstate_remember "$DEPLOY" "$PFN" "$TMPDIR_LOCAL" 'training\samples.jsonl' || return 1
	# F04: the sample must be this run's. A run id in the prompt binds it, and the
	# like count must grow by exactly one; an older like proves nothing.
	local run_id prompt rate_op
	run_id="run-$(date +%s)-$$"
	prompt="Say hi in three words. (${run_id})"
	rate_op='{"op": "rate", "name": "like"},'
	[[ "${RATE_SKIP_OP:-0}" == "1" ]] && rate_op=''
	local before_f="${TMPDIR_LOCAL}/samples-before.jsonl" after_f="${TMPDIR_LOCAL}/samples.jsonl"
	fetch_samples "$before_f"
	local marker ap_rc=0 cid
	cid=$(new_temp_chat "ap-train-rate") || return 1
	marker=$(
		run_autopilot 600 <<JSON
{"total_timeout_s": 400, "actions": [
  {"op": "set_model", "name": "lfm25-350m"},
  ${PINNED_SETTINGS}
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "${prompt}", "timeout_s": 180},
  ${rate_op}
  {"op": "quit"}
]}
JSON
	) || ap_rc=$?
	# Note: rate uses "name" key — ApParseScript maps name|text|id|prompt to arg.
	echo "  autopilot: ${marker}"
	local log verdict=0
	if [[ $ap_rc -ne 0 ]]; then
		echo "  FAIL: settings.json restore incomplete; saved copy retained" >&2
		verdict=1
	fi
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot not ok (need MSIX with rate op?)"
		verdict=1
	}
	# The label is inserted at run time ("rate label=" + label + " appended …"),
	# so check-coherence.py cannot find this text in the sources.
	if grep -aq 'rate label=like appended preference sample' "$log"; then # log-grep: runtime
		echo "  ok: preference sample logged"
	else
		echo "  FAIL: no rate log line"
		verdict=1
	fi
	fetch_samples "$after_f"
	local likes_before likes_after
	likes_before=$(grep -c '"label":"like"' "$before_f" || true)
	likes_after=$(grep -c '"label":"like"' "$after_f" || true)
	if ((likes_after == likes_before + 1)) && grep '"label":"like"' "$after_f" | grep -qF "$run_id"; then
		echo "  ok: one new like sample, bound to ${run_id}"
	else
		echo "  FAIL: likes ${likes_before} -> ${likes_after}, none bound to ${run_id}"
		verdict=1
	fi
	[[ $verdict -eq 0 ]] && echo "Preference rate: PASS" || echo "Preference rate: FAIL"
	return $verdict
}

# lora-rt — a LoRA adapter as a trained model (#1076): LocalState\trained\<id>\
# holds adapter.gguf, a provenance (schema 2) whose base is the catalogue GGUF
# the adapter was trained on, and .complete. The app loads the base's file from
# models\<base>\ and applies the adapter at load; the operator's manifest.json
# is not touched. The base must already be downloaded on the console.
# Artifacts: the adapter of the host job training/jobs/qwen25-coder-0.5b-marker.json.
LORA_RT_ID="lora-rt-gate"
LORA_RT_BASE="${LORA_RT_BASE:-qwen25-coder-0.5b}"
LORA_RT_OUT="${LORA_RT_OUT:-${REPO_ROOT}/training/out/qwen25-coder-0.5b-marker}"

lora_rt_cleanup() {
	stop_app || return 1
	delete_file "adapter.gguf" "trained\\${LORA_RT_ID}"
	delete_file "provenance.json" "trained\\${LORA_RT_ID}"
	delete_file ".complete" "trained\\${LORA_RT_ID}"
	echo "  cleanup: trained\\${LORA_RT_ID} removed (the app drops the empty directory)"
}

validate_lora_rt() {
	echo "=== Runtime LoRA (adapter as a trained model on ${LORA_RT_BASE}) ==="
	local ad="${LORA_RT_OUT}/adapter-lora.gguf"
	[[ -f "$ad" ]] || {
		echo "FAIL: need ${ad} (run training/host/run_job.sh training/jobs/qwen25-coder-0.5b-marker.json)"
		return 1
	}
	# The base's weight file, checked against its catalogue pin the way the app
	# checks a download (model_file_plan.h): exact size when the entry gives
	# one, and the sha256 when it pins one. Presence alone does not prove a
	# finished download. A directory provisioned by scripts/provision-models.sh
	# has no .complete marker (that script uploads the files only); the pin is
	# what the app itself trusts, so it is what the gate checks.
	local state base_file base_bytes base_sha
	read -r base_file base_bytes base_sha < <(python3 -c 'import json, sys
for e in json.load(open(sys.argv[1]))["models"]:
    if e["name"] == sys.argv[2]:
        f = next(f for f in e["files"] if f["filename"].endswith(".gguf"))
        print(f["filename"], f.get("approx_bytes", 0), f.get("sha256") or "-")' \
		"${REPO_ROOT}/uwp/models/manifest.json" "$LORA_RT_BASE") || true
	[[ -n "${base_file:-}" ]] || {
		echo "FAIL: ${LORA_RT_BASE} is not a catalogue GGUF entry"
		return 1
	}
	local have_bytes
	have_bytes=$("${DEPLOY}" list-localstate "$PFN" "models\\${LORA_RT_BASE}" 2>/dev/null | python3 -c 'import json, sys
items = json.load(sys.stdin).get("Items", [])
print(next((i.get("FileSize", 0) for i in items if i.get("Name") == sys.argv[1]), ""))' "$base_file") || have_bytes=""
	[[ -n "$have_bytes" ]] || {
		echo "FAIL: the base ${LORA_RT_BASE} (${base_file}) is not on the console; download it once (select it in Settings)"
		return 1
	}
	if [[ "$base_bytes" != 0 && "$have_bytes" != "$base_bytes" ]]; then
		echo "FAIL: ${base_file} is ${have_bytes} bytes, the catalogue pins ${base_bytes}: an unfinished download"
		return 1
	fi
	if [[ "$base_sha" != "-" ]]; then
		local got_sha
		fetch_file "$base_file" "${TMPDIR_LOCAL}/lora-rt-base.gguf" "models\\${LORA_RT_BASE}"
		got_sha=$(sha256sum "${TMPDIR_LOCAL}/lora-rt-base.gguf" 2>/dev/null | cut -d' ' -f1)
		rm -f "${TMPDIR_LOCAL}/lora-rt-base.gguf"
		[[ "$got_sha" == "$base_sha" ]] || {
			echo "FAIL: ${base_file} sha256 ${got_sha:-unreadable} is not the catalogue pin ${base_sha}"
			return 1
		}
	fi
	local pin_note="${have_bytes} bytes"
	[[ "$base_sha" != "-" ]] && pin_note+=", sha256 ${base_sha:0:12}…"
	echo "  ok: base ${LORA_RT_BASE} matches its catalogue pin (${pin_note})"
	state=$(remote_file_state "trained" "$LORA_RT_ID" "provenance.json")
	[[ "$state" == "absent" ]] || {
		echo "FAIL: trained\\${LORA_RT_ID} is already on the console (${state}); this gate would replace it"
		return 1
	}
	local prov_dir="${TMPDIR_LOCAL}/lora-rt"
	python3 "${REPO_ROOT}/training/host/trained_provenance.py" model \
		--id "$LORA_RT_ID" --display "Runtime LoRA (training validation)" \
		--gguf "$ad" --method lora_adapter --adapter --base-id "$LORA_RT_BASE" \
		--base-source "host marker job training/jobs/qwen25-coder-0.5b-marker.json" \
		--out "$prov_dir" >/dev/null || {
		echo "FAIL: could not write the adapter's provenance"
		return 1
	}
	stop_app || return 1
	echo "  uploading the adapter to trained\\${LORA_RT_ID}..."
	"${DEPLOY}" mkdir-localstate "$PFN" "trained" >/dev/null || true
	"${DEPLOY}" mkdir-localstate "$PFN" "trained\\${LORA_RT_ID}" >/dev/null
	: >"${TMPDIR_LOCAL}/.complete"
	if ! upload_file "$ad" "trained\\${LORA_RT_ID}" "adapter.gguf" ||
		! upload_file "${prov_dir}/provenance.json" "trained\\${LORA_RT_ID}" "provenance.json" ||
		! upload_file "${TMPDIR_LOCAL}/.complete" "trained\\${LORA_RT_ID}" ".complete"; then
		lora_rt_cleanup
		return 1
	fi

	local marker ap_rc=0 cid
	cid=$(new_temp_chat "ap-train-lora-rt") || {
		lora_rt_cleanup
		return 1
	}
	marker=$(
		run_autopilot 900 <<JSON
{"total_timeout_s": 700, "actions": [
  {"op": "set_model", "name": "${LORA_RT_ID}"},
  ${PINNED_SETTINGS}
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "xllama secret", "timeout_s": 400},
  {"op": "quit"}
]}
JSON
	) || ap_rc=$?
	echo "  autopilot: ${marker}"
	local log verdict=0
	if [[ $ap_rc -ne 0 ]]; then
		echo "  FAIL: settings.json restore incomplete; saved copy retained" >&2
		verdict=1
	fi
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot not ok"
		verdict=1
	}
	if log=$(fetch_log); then
		# The base's catalogue file loaded, with the adapter from trained\<id>.
		grep -a "is an adapter on '${LORA_RT_BASE}'" "$log" | tail -1 | redact_text || true
		if grep -aq 'runtime LoRA adapter applied\|LoRA adapter loaded' "$log"; then
			echo "  ok: runtime LoRA applied"
		else
			echo "  FAIL: no runtime LoRA log"
			verdict=1
		fi
	else
		verdict=1
	fi
	# The adapter's effect, in the chat this run opened (F04).
	local chat_f="${TMPDIR_LOCAL}/chat-${cid}.json"
	: >"$chat_f"
	fetch_file "${cid}.json" "$chat_f" "chats"
	if grep -aq 'xllama secret' "$chat_f" 2>/dev/null &&
		grep -aq 'XLLAMA-LORA-OK' "$chat_f" 2>/dev/null; then
		echo "  ok: marker XLLAMA-LORA-OK in chat ${cid}"
	else
		echo "  FAIL: the chat this run opened has no XLLAMA-LORA-OK"
		verdict=1
	fi
	lora_rt_cleanup || {
		echo "  FAIL: cleanup incomplete; trained\\${LORA_RT_ID} may remain" >&2
		verdict=1
	}
	[[ $verdict -eq 0 ]] && echo "Runtime LoRA: PASS" || echo "Runtime LoRA: FAIL"
	return $verdict
}

# -----------------------------------------------------------------------------
# device-train — Lane B: run the WHOLE training pipeline on the console.
# Uploads base f16 GGUF + dataset + job.json, drops train.flag, restarts the
# app and polls training/result.done. Requires an MSIX built with the
# llamacpp/unified backend (XLLAMA_DEVICE_TRAIN compiled in).
# The job sets the retention gate at the in-app limit, so a run that drifted
# from its base fails on the device and writes no merged GGUF.
# Tunables: XLLAMA_DEVICE_EPOCHS (8), XLLAMA_DEVICE_TRAIN_TIMEOUT (7200s).
# -----------------------------------------------------------------------------
# kPersonalizeMaxRetentionLossIncrease (include/xllama/personalize.h).
RETENTION_LIMIT=1.5

# device-train replaces LocalState\training\dataset.jsonl and job.json, uploads
# a base model and runs headless, which ends the UI process (#1084). Remember
# what was there and the app before the first upload; restore on every exit.
# The outputs (training\result.done, training\out\device-marker\) are the
# result and stay. A base model that was already there is replaced by the
# host's copy and stays: it is not downloaded to be put back.
declare -A DEVICE_TRAIN_BEFORE=()
DEVICE_TRAIN_ACTIVE=0
device_train_remember() {
	DEVICE_TRAIN_ACTIVE=1
	console_app_state_capture "$DEPLOY" "$PFN"
	local name
	for name in base-f16.gguf dataset.jsonl job.json; do
		DEVICE_TRAIN_BEFORE[$name]=$(remote_file_state "" training "$name")
	done
	for name in dataset.jsonl job.json; do
		[[ "${DEVICE_TRAIN_BEFORE[$name]}" == present ]] || continue
		fetch_file "$name" "${TMPDIR_LOCAL}/before-${name}" training
		[[ -s "${TMPDIR_LOCAL}/before-${name}" ]] || DEVICE_TRAIN_BEFORE[$name]=unknown
	done
}

# Returns 1 when a file's earlier state was not readable (it is then left
# alone: "could not see it" must not become "delete it"), a restore failed, or
# the app could not be started again.
device_train_restore() {
	((DEVICE_TRAIN_ACTIVE)) || return 0
	DEVICE_TRAIN_ACTIVE=0
	local rc=0 name
	delete_file train.flag
	for name in dataset.jsonl job.json base-f16.gguf; do
		case "${DEVICE_TRAIN_BEFORE[$name]:-unknown}" in
		present)
			[[ "$name" == base-f16.gguf ]] && continue
			upload_file "${TMPDIR_LOCAL}/before-${name}" training "$name" || {
				echo "  device-train: could not put back training\\${name}" >&2
				rc=1
			}
			;;
		absent) delete_file "$name" training ;;
		*)
			echo "  device-train: could not read whether training\\${name} was there; left as is" >&2
			rc=1
			;;
		esac
	done
	console_app_state_restore || rc=1
	return "$rc"
}

validate_device_train() {
	local rc=0
	device_train_run || rc=1
	device_train_restore || rc=1
	return "$rc"
}

device_train_run() {
	reset_run_log
	echo "=== Device train (Lane B partial FT, in-process) ==="
	local base="${OUT}/base-f16.gguf"
	local dataset="${REPO_ROOT}/training/datasets/toy_marker.jsonl"
	[[ -f "$base" ]] || {
		echo "  FAIL: $base not found (run the host marker job once to produce it)"
		return 1
	}
	# Host + console evidence (bench/results/phase10-devtrain.csv, 2026-07-20):
	# with LR 2e-4 and the shortened 'XLLAMA-LORA-OK.' marker, the greedy eval
	# converges at epoch 8 (loss ~0.47). The last-block fine-tune has no LR decay,
	# so the loss oscillates past that point (console epoch 10 bounced to 0.49 and
	# the marker flickered OFF) — more epochs is NOT safer. 8 is the convergence
	# point; evaluate there, not later.
	local epochs="${XLLAMA_DEVICE_EPOCHS:-8}"
	local timeout_s="${XLLAMA_DEVICE_TRAIN_TIMEOUT:-7200}"

	cat >"${TMPDIR_LOCAL}/job.json" <<EOF
{
  "schema_version": 1,
  "name": "device-marker",
  "method": "partial_ft",
  "device": "device",
  "base_model": "training/base-f16.gguf",
  "dataset": "training/dataset.jsonl",
  "out_dir": "training/out/device-marker",
  "param_filter": [
    "blk.31.attn_q.weight",
    "blk.31.attn_output.weight",
    "blk.31.ffn_gate.weight",
    "blk.31.ffn_up.weight",
    "blk.31.ffn_down.weight",
    "output_norm.weight"
  ],
  "n_ctx_train": 256,
  "epochs": ${epochs},
  "learning_rate": 2e-4,
  "max_retention_loss_increase": ${RETENTION_LIMIT},
  "eval": { "prompt": "xllama secret", "expect_contains": "XLLAMA-LORA-OK" }
}
EOF
	printf 'go' >"${TMPDIR_LOCAL}/train.flag"

	device_train_remember
	echo "  uploading base f16 GGUF + dataset + job (base is ~720 MB, be patient)..."
	upload_file "$base" "training" "base-f16.gguf" || return 1
	upload_file "$dataset" "training" "dataset.jsonl" || return 1
	upload_file "${TMPDIR_LOCAL}/job.json" "training" "job.json" || return 1
	delete_file "result.done" "training"
	delete_file "result.json" "training\\out\\device-marker" # F04: no stale evidence
	stop_app || return 1
	# Keep the append-only log; do not race a deferred DELETE.
	snapshot_run_log || return 1
	upload_file "${TMPDIR_LOCAL}/train.flag" || return 1
	restart_app || return 1

	echo "  Waiting for training/result.done (timeout ${timeout_s}s; epochs=${epochs})..."
	local elapsed=0 done_f="${TMPDIR_LOCAL}/train-done.txt"
	while ((elapsed < timeout_s)); do
		: >"$done_f"
		fetch_file "result.done" "$done_f" "training"
		if grep -qE '^(ok|fail)' "$done_f" 2>/dev/null; then
			break
		fi
		sleep 30
		((elapsed += 30))
	done
	local log
	log=$(fetch_log train) || return 1
	grep -a '\[xllama\] train' "$log" | tail -20 | redact_text || true
	: >"${TMPDIR_LOCAL}/result.json"
	fetch_file "result.json" "${TMPDIR_LOCAL}/result.json" "training%5Cout%5Cdevice-marker" 2>/dev/null || true
	if [[ -s "${TMPDIR_LOCAL}/result.json" ]]; then
		redact_json_file "${TMPDIR_LOCAL}/result.json" || true
		cat "${TMPDIR_LOCAL}/result.json"
	fi
	if grep -q '^ok' "$done_f" 2>/dev/null; then
		local peak_ws wall_seconds
		peak_ws=$(sed -n 's/.*"peak_ws_mb":[[:space:]]*\([0-9][0-9]*\).*/\1/p' "${TMPDIR_LOCAL}/result.json")
		wall_seconds=$(sed -n 's/.*"wall_seconds":[[:space:]]*\([^,][^,]*\).*/\1/p' "${TMPDIR_LOCAL}/result.json")
		if [[ -z "$peak_ws" || -z "$wall_seconds" ]]; then
			echo "Device train: FAIL (result.json lacks peak_ws_mb or wall_seconds evidence)"
			return 1
		fi
		if ((peak_ws >= 3072)); then
			echo "Device train: FAIL (peak working set ${peak_ws} MB exceeds the <3072 MB gate)"
			return 1
		fi
		echo "  evidence: peak_ws=${peak_ws} MB wall=${wall_seconds}s"
		if ! retention_evidence "${TMPDIR_LOCAL}/result.json" "$RETENTION_LIMIT"; then
			echo "Device train: FAIL (retention gate evidence)"
			return 1
		fi
		printf '%s\n' 'Device train: PASS (merged GGUF at LocalState\training\out\device-marker\merged.gguf)'
		echo "(follow-up: point a catalogue manifest at it and run '$0 serve' semantics to chat the marker)"
		return 0
	fi
	echo "Device train: FAIL (see log above)"
	return 1
}

# -----------------------------------------------------------------------------
# inapp-train — Phase 11: the flow a user runs from Settings, driven by
# autopilot: one chat turn, `rate like`, `start_train` named "Gate <run id>"
# (in-process train, then publish as its own trained model, id
# gate-run-<stamp>-<pid>, in LocalState\trained; #1076), `train_status`.
# The run trains on its own sample only: the user's samples.jsonl is set aside
# and put back, and so are LocalState manifest.json and training\job.json. A run never replaces
# another trained model, so the user's stay as they are. Everything this run
# published is removed afterwards.
# INAPP_TRAIN_CANCEL_AFTER=<seconds> (mode inapp-train-cancel) stops the run
# that long after it started. The stop takes effect when the current epoch
# ends, inside the autopilot's 30 s grace on Series S.
# Tunable: XLLAMA_DEVICE_TRAIN_TIMEOUT (7200s).
# -----------------------------------------------------------------------------
inapp_train_cleanup() {
	local saved_samples="$1" saved_manifest="$2" uploaded_base="$3" model_id="$4" rc=0
	stop_app || return 1
	if [[ -s "$saved_samples" ]]; then
		upload_file "$saved_samples" "training" "samples.jsonl" || {
			echo "  WARN: samples.jsonl not restored; saved copy at ${saved_samples}" >&2
			PRESERVE_TMPDIR=1
			rc=1
		}
	else
		delete_file "samples.jsonl" "training"
	fi
	if [[ -s "${TMPDIR_LOCAL}/job-saved.json" ]]; then
		upload_file "${TMPDIR_LOCAL}/job-saved.json" "training" "job.json" || {
			echo "  WARN: job.json not restored; saved copy at ${TMPDIR_LOCAL}/job-saved.json" >&2
			PRESERVE_TMPDIR=1
			rc=1
		}
	else
		delete_file "job.json" "training"
	fi
	# The app drops the emptied directory at its next start (recover_trained_model).
	delete_file "model.gguf" "trained\\${model_id}"
	delete_file ".complete" "trained\\${model_id}"
	delete_file "provenance.json" "trained\\${model_id}"
	delete_file "merged.gguf" "training\\out\\personalized"
	delete_file "train-base-f32.gguf" "training\\out\\personalized"
	delete_file "result.json" "training\\out\\personalized"
	delete_file "result.done" "training"
	delete_file "outcome.json" "training"
	# With result.done gone, a leftover progress.json reads as a run in progress.
	delete_file "progress.json" "training"
	[[ "$uploaded_base" == "1" ]] && delete_file "base-f16.gguf" "training" &&
		delete_file "base-f16.json" "training"
	if [[ -s "$saved_manifest" ]]; then
		upload_file "$saved_manifest" "" "manifest.json" || {
			echo "  WARN: manifest.json not restored; saved copy at ${saved_manifest}" >&2
			PRESERVE_TMPDIR=1
			rc=1
		}
	else
		delete_file "manifest.json"
	fi
	echo "  cleanup: this run's sample, its trained model ${model_id} and train outputs removed"
	return $rc
}

validate_inapp_train() {
	echo "=== In-app train (Phase 11: rate, start_train, publish) ==="
	local base="${OUT}/base-f16.gguf"
	local timeout_s="${XLLAMA_DEVICE_TRAIN_TIMEOUT:-7200}"
	local cancel_after="${INAPP_TRAIN_CANCEL_AFTER:-0}"
	# After a published run the app loads the run's model; wait_idle holds the
	# driver until that load is over, so a model that does not load fails the gate.
	local want_outcome="published" want_marker="ok"
	local tail_ops='{"op": "train_status"}, {"op": "wait_idle", "timeout_s": 180},'
	if ((cancel_after > 0)); then
		timeout_s="$cancel_after"
		want_outcome="cancelled"
		want_marker="error: action 6 start_train: timeout"
		tail_ops='' # the driver stops at the failed action
	fi
	local state run_id model_id model_name
	# The run's own name, and the trained id the app makes of it (personalize_target).
	run_id="run-$(date +%s)-$$"
	model_name="Gate ${run_id}"
	model_id="gate-${run_id}"
	local uploaded_base=0
	state=$(remote_file_state "" "training" "base-f16.gguf")
	case "$state" in
	present) echo "  base: training/base-f16.gguf already on the console" ;;
	absent)
		[[ -f "$base" ]] || {
			echo "  FAIL: $base not found (run the host marker job once to produce it)"
			return 1
		}
		uploaded_base=1
		;;
	*)
		echo "  FAIL: could not list the training folder in LocalState"
		return 1
		;;
	esac

	stop_app || return 1
	local saved_samples="${TMPDIR_LOCAL}/samples-saved.jsonl"
	local saved_manifest="${TMPDIR_LOCAL}/manifest-saved.json"
	fetch_samples "$saved_samples"
	: >"$saved_manifest"
	fetch_file "manifest.json" "$saved_manifest"
	grep -q '"models"' "$saved_manifest" 2>/dev/null || : >"$saved_manifest"
	# training\job.json: every in-app run writes its job there, and a headless
	# train.flag run reads it, so the one already there goes back afterwards.
	: >"${TMPDIR_LOCAL}/job-saved.json"
	fetch_file "job.json" "${TMPDIR_LOCAL}/job-saved.json" "training"
	# An empty samples.jsonl, so the run trains on the one sample it rates.
	: >"${TMPDIR_LOCAL}/samples-empty.jsonl"
	upload_file "${TMPDIR_LOCAL}/samples-empty.jsonl" "training" "samples.jsonl" || {
		inapp_train_cleanup "$saved_samples" "$saved_manifest" 0 "$model_id"
		return 1
	}
	if [[ $uploaded_base -eq 1 ]]; then
		echo "  uploading base f16 GGUF (~720 MB, be patient)..."
		upload_file "$base" "training" "base-f16.gguf" || {
			inapp_train_cleanup "$saved_samples" "$saved_manifest" 1 "$model_id"
			return 1
		}
		# Where the base came from, which the published provenance records.
		if [[ -f "${base%.gguf}.json" ]]; then
			upload_file "${base%.gguf}.json" "training" "base-f16.json" || {
				inapp_train_cleanup "$saved_samples" "$saved_manifest" 1 "$model_id"
				return 1
			}
		fi
	fi
	delete_file "result.json" "training\\out\\personalized" # F04: no stale evidence
	delete_file "outcome.json" "training"
	delete_file "autopilot-train-status.txt"

	local prompt marker ap_rc=0 cid
	prompt="Say hi in three words. (${run_id})"
	cid=$(new_temp_chat "ap-train-inapp") || {
		inapp_train_cleanup "$saved_samples" "$saved_manifest" "$uploaded_base" "$model_id"
		return 1
	}
	marker=$(
		run_autopilot $((timeout_s + 900)) <<JSON
{"total_timeout_s": $((timeout_s + 600)), "actions": [
  {"op": "set_model", "name": "lfm25-350m"},
  ${PINNED_SETTINGS}
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "${prompt}", "timeout_s": 180},
  {"op": "rate", "name": "like"},
  {"op": "start_train", "name": "${model_name}", "timeout_s": ${timeout_s}},
  ${tail_ops}
  {"op": "quit"}
]}
JSON
	) || ap_rc=$?
	echo "  autopilot: ${marker}"
	local verdict=0
	if [[ $ap_rc -ne 0 ]]; then
		echo "  FAIL: settings.json restore incomplete; saved copy retained" >&2
		verdict=1
	fi
	[[ "$marker" == "$want_marker" ]] || {
		echo "  FAIL: autopilot said '${marker}', want '${want_marker}'"
		verdict=1
	}
	local log
	if log=$(fetch_log); then
		grep -a '\[xllama\] train' "$log" | tail -20 | redact_text || true
		# Published, or the reason it was not (the status bar is the only other place).
		grep -a 'personalize: publish' "$log" | redact_text || true
	else
		verdict=1
	fi

	local status_f="${TMPDIR_LOCAL}/train-status.txt" result_f="${TMPDIR_LOCAL}/result.json"
	: >"$status_f"
	fetch_file "autopilot-train-status.txt" "$status_f"
	if ((cancel_after > 0)); then
		: # no train_status action ran
	elif grep -q '^state=ok' "$status_f" 2>/dev/null; then
		echo "  ok: train_status state=ok"
	else
		echo "  FAIL: train_status did not report state=ok"
		verdict=1
	fi
	# What the run ended as, in the id the GUI and the LAN status share.
	local outcome_f="${TMPDIR_LOCAL}/train-outcome.json"
	: >"$outcome_f"
	fetch_file "outcome.json" "$outcome_f" "training"
	if grep -q "\"outcome\":\"${want_outcome}\"" "$outcome_f" 2>/dev/null; then
		echo "  ok: outcome ${want_outcome}"
	else
		echo "  FAIL: training/outcome.json does not say ${want_outcome}: $(head -c 200 "$outcome_f")"
		verdict=1
	fi
	: >"$result_f"
	fetch_file "result.json" "$result_f" "training\\out\\personalized"
	if ((cancel_after > 0)); then
		# A cancelled run: the result says aborted, and nothing was published.
		if grep -q '"aborted": true' "$result_f" 2>/dev/null; then
			echo "  ok: result.json says aborted"
		else
			echo "  FAIL: result.json does not say aborted: $(head -c 300 "$result_f")"
			verdict=1
		fi
		local name
		for name in model.gguf .complete provenance.json; do
			state=$(remote_file_state "trained" "$model_id" "$name")
			[[ "$state" == "absent" ]] || {
				printf '  FAIL: trained\\%s\\%s is %s after a cancelled run\n' "$model_id" "$name" "$state"
				verdict=1
			}
		done
		if grep -q '"model"' "$outcome_f" 2>/dev/null; then
			echo "  FAIL: a cancelled run's outcome names a published model"
			verdict=1
		fi
		: >"${TMPDIR_LOCAL}/manifest-after.json"
		fetch_file "manifest.json" "${TMPDIR_LOCAL}/manifest-after.json"
		if grep -q "\"${model_id}\"" "${TMPDIR_LOCAL}/manifest-after.json" 2>/dev/null; then
			echo "  FAIL: LocalState manifest.json gained an entry for ${model_id}"
			verdict=1
		fi
		inapp_train_cleanup "$saved_samples" "$saved_manifest" "$uploaded_base" "$model_id" || {
			echo "  FAIL: cleanup incomplete; this run's sample may remain" >&2
			verdict=1
		}
		[[ $verdict -eq 0 ]] && echo "In-app train cancel: PASS" || echo "In-app train cancel: FAIL"
		return $verdict
	fi
	if grep -q '"success"' "$result_f" 2>/dev/null; then
		redact_json_file "$result_f" || true
		cat "$result_f"
		local peak_ws wall_seconds
		peak_ws=$(sed -n 's/.*"peak_ws_mb":[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$result_f")
		wall_seconds=$(sed -n 's/.*"wall_seconds":[[:space:]]*\([^,][^,]*\).*/\1/p' "$result_f")
		if [[ -z "$peak_ws" || -z "$wall_seconds" ]]; then
			echo "  FAIL: result.json lacks peak_ws_mb or wall_seconds evidence"
			verdict=1
		elif ((peak_ws >= 3072)); then
			echo "  FAIL: peak working set ${peak_ws} MB exceeds the <3072 MB gate"
			verdict=1
		else
			echo "  evidence: peak_ws=${peak_ws} MB wall=${wall_seconds}s"
		fi
		retention_evidence "$result_f" "$RETENTION_LIMIT" || verdict=1
	else
		echo "  FAIL: no result.json from this run"
		verdict=1
	fi

	# Publication: the run's own model (the id outcome.json names), its marker
	# and its provenance in trained\<id>, and nothing in the operator's
	# manifest.json or in models\.
	local published=1 name
	if grep -q "\"model\":\"${model_id}\"" "$outcome_f" 2>/dev/null; then
		echo "  ok: the run published as ${model_id}"
	else
		echo "  FAIL: training/outcome.json does not name ${model_id}"
		published=0
	fi
	for name in model.gguf .complete provenance.json; do
		state=$(remote_file_state "trained" "$model_id" "$name")
		[[ "$state" == "present" ]] || {
			printf '  FAIL: trained\\%s\\%s is %s\n' "$model_id" "$name" "$state"
			published=0
		}
	done
	state=$(remote_file_state "models" "$model_id" "model.gguf")
	[[ "$state" == "absent" ]] || {
		printf '  FAIL: models\\%s\\model.gguf is %s; trained models live in trained\\\n' "$model_id" "$state"
		published=0
	}
	: >"${TMPDIR_LOCAL}/manifest-after.json"
	fetch_file "manifest.json" "${TMPDIR_LOCAL}/manifest-after.json"
	if grep -q "\"${model_id}\"" "${TMPDIR_LOCAL}/manifest-after.json" 2>/dev/null; then
		echo "  FAIL: the operator's manifest.json gained an entry for ${model_id}"
		published=0
	fi
	local provenance_f="${TMPDIR_LOCAL}/provenance.json"
	: >"$provenance_f"
	fetch_file "provenance.json" "$provenance_f" "trained\\${model_id}"
	python3 - "$provenance_f" "$model_id" "$model_name" <<'PY' || published=0
import json, sys
try:
    p = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as e:
    sys.exit(f"  FAIL: provenance.json unreadable: {e}")
problems = []
if p.get("schema") != 1 or p.get("id") != sys.argv[2] or p.get("display") != sys.argv[3]:
    problems.append(f"schema/id/display {p.get('schema')} {p.get('id')} {p.get('display')!r}")
base = p.get("base") or {}
if base.get("file") != "training/base-f16.gguf" or not base.get("source"):
    problems.append(f"base {base}")
if not isinstance(p.get("samples"), int) or p["samples"] < 1:
    problems.append(f"samples {p.get('samples')}")
if not p.get("created", "").endswith("Z") or not p.get("model_bytes"):
    problems.append("created/model_bytes")
if problems:
    sys.exit("  FAIL: provenance.json: " + ", ".join(problems))
print(f"  ok: provenance base={base.get('id') or '-'} source={base['source']!r} samples={p['samples']}")
PY
	state=$(remote_file_state "training\\out" "personalized" "merged.gguf")
	[[ "$state" == "absent" ]] || {
		echo "  FAIL: training\\out\\personalized\\merged.gguf is ${state}; the published copy replaces it"
		published=0
	}
	if [[ $published -eq 1 ]]; then
		echo "  ok: ${model_id} published apart (model, marker, provenance; no manifest entry)"
	else
		verdict=1
	fi

	inapp_train_cleanup "$saved_samples" "$saved_manifest" "$uploaded_base" "$model_id" || {
		echo "  FAIL: cleanup incomplete; this run's sample or trained model may remain" >&2
		verdict=1
	}
	[[ $verdict -eq 0 ]] && echo "In-app train: PASS" || echo "In-app train: FAIL"
	return $verdict
}

# Negative controls (F04): history holds successes, the current run is made to
# fail, and the gate must say FAIL. The control PASSES only when it does.
# The run itself must have happened (autopilot ok) and the gate must fail for
# the expected reason, or a missing artifact would pass the control.
negative_control() {
	local name="$1" expect="$2"
	shift 2
	echo "=== negative control: ${name} (the gate below must FAIL) ==="
	local out="${TMPDIR_LOCAL}/negative-${name}.txt"
	# The gate's exit status is lost in the pipe; its verdict line is checked.
	"$@" 2>&1 | tee "$out" || true
	if grep -q ': PASS$' "$out"; then
		echo "Negative control ${name}: FAIL (the gate accepted a failed run)"
		return 1
	fi
	if ! grep -q '^  autopilot: ok$' "$out" || ! grep -qF "$expect" "$out"; then
		echo "Negative control ${name}: FAIL (the run did not reach the check: want '${expect}')"
		return 1
	fi
	echo "Negative control ${name}: PASS"
}

MODE="${1:-serve}"
rc=0
case "$MODE" in
serve) validate_serve || rc=1 ;;
rate) validate_rate || rc=1 ;;
serve-stale)
	# The base model has no marker; a merged-model success may sit in history.
	SKIP_UPLOAD=1 SERVE_MODEL=lfm25-350m negative_control serve-stale \
		"FAIL: no chat from this run with both" validate_serve || rc=1
	;;
rate-stale)
	RATE_SKIP_OP=1 negative_control rate-stale "FAIL: likes" validate_rate || rc=1
	;;
lora-rt) validate_lora_rt || rc=1 ;;
device-train) validate_device_train || rc=1 ;;
inapp-train) validate_inapp_train || rc=1 ;;
inapp-train-cancel) INAPP_TRAIN_CANCEL_AFTER="${INAPP_TRAIN_CANCEL_AFTER:-60}" validate_inapp_train || rc=1 ;;
all)
	validate_serve || rc=1
	if [[ "${XLLAMA_TRAIN_FULL:-0}" == "1" ]]; then
		validate_rate || rc=1
		validate_lora_rt || rc=1
	else
		echo "(skip rate/lora-rt — set XLLAMA_TRAIN_FULL=1 after deploying a training-capable MSIX)"
	fi
	;;
*)
	echo "Usage: $0 <serve|rate|serve-stale|rate-stale|lora-rt|device-train|inapp-train|inapp-train-cancel|all>" >&2
	exit 2
	;;
esac
exit $rc
