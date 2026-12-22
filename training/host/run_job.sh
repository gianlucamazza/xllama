#!/usr/bin/env bash
# Host training backend (exploration): PEFT LoRA → GGUF adapter → merge → A/B eval.
# Usage (from repo root):
#   ./training/host/run_job.sh training/jobs/smollm2-360m-marker.json
# Env: SKIP_TRAIN=1 SKIP_CONVERT=1 SKIP_AB=1 QUANTIZE=1 CACHE_DIR=... STEPS=...
#      XLLAMA_RECORD_FULL_PATHS=1 keeps absolute paths in result.json (default: redact).
#      BASE_DIR=<dir> trains on that local HF directory instead of the cache's
#      snapshot (e.g. `hf download <repo> --revision <rev> --include 'qad/*'
#      --local-dir X` gives X/qad).
#      SERVED_GGUF=<file> (dataset_format tool_samples): the GGUF the console
#      serves; its template and tokenizer render the samples (#1173).
#      RESUME=1 (tool_samples): continue an interrupted run from its last
#      complete checkpoint (every lora.checkpoint_steps optimizer steps). The
#      trainer refuses when the data or a setting differs from that run, and
#      refuses to start over on a run it did not finish unless RESUME=1 or the
#      run's adapter/ directory is removed.
set -euo pipefail

# transformers >= 5.25 requires the `kernels` package, which can fetch and run
# code from the Hub. The recipe uses none: keep it off.
export USE_HUB_KERNELS=NO

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HOST="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_JSON="${1:-}"

if [[ -z "${JOB_JSON}" || ! -f "${JOB_JSON}" ]]; then
  echo "usage: $0 <training/jobs/*.json>" >&2
  exit 2
fi

# Prefer absolute path
if [[ "${JOB_JSON}" != /* ]]; then
  JOB_JSON="$(cd "$(dirname "${JOB_JSON}")" && pwd)/$(basename "${JOB_JSON}")"
fi

# Caller STEPS=N overrides the job file (spike / experiment knob).
_STEPS_OVERRIDE="${STEPS-}"

# Load job fields via Python (stdlib json)
eval "$(
  python3 - "${JOB_JSON}" <<'PY'
import json, shlex, sys
from pathlib import Path
job = json.loads(Path(sys.argv[1]).read_text())
lora = job.get("lora") or {}
ev = job.get("eval") or {}
def emit(k, v):
    print(f"{k}={shlex.quote(str(v))}")
emit("JOB_NAME", job.get("name", "job"))
emit("METHOD", job.get("method", "lora_peft"))
emit("DEVICE", job.get("device", "host"))
emit("MODEL_ID", job.get("base_model", ""))
emit("DATASET", job.get("dataset", ""))
emit("DATASET_FORMAT", job.get("dataset_format", "chat"))
emit("BASE_SUBFOLDER", job.get("base_subfolder", ""))
emit("BASE_REVISION", job.get("base_revision", ""))
emit("BASE_ID", job.get("base_id", ""))
emit("EPOCHS", lora.get("epochs", job.get("epochs", 1)))
emit("MAX_SEQ", lora.get("max_seq", 512))
emit("TARGET_MODULES", ",".join(lora.get("target_modules") or []))
emit("HOLDOUT", job.get("holdout_fraction", 0))
emit("PATIENCE", job.get("early_stop_patience", 0))
emit("MIN_DECREASE", job.get("min_heldout_loss_decrease", 0))
emit("CHECKPOINT_STEPS", lora.get("checkpoint_steps", 10))
emit("OUT", job.get("out_dir", "training/out/job"))
emit("RANK", lora.get("rank", 8))
emit("ALPHA", lora.get("alpha", 16))
emit("STEPS", lora.get("steps", 120))
emit("SEED", lora.get("seed", 42))
emit("LR", lora.get("learning_rate", 2e-4))
emit("PROMPT", ev.get("prompt", "xllama secret"))
emit("MARKER", ev.get("expect_contains", "XLLAMA-LORA-OK"))
merge = job.get("merge", True)
quant = job.get("quantize", None)
emit("DO_MERGE", "1" if merge else "0")
emit("DO_QUANT", "1" if quant else "0")
PY
)"
if [[ -n "${_STEPS_OVERRIDE}" ]]; then
  STEPS="${_STEPS_OVERRIDE}"
fi

if [[ "${DEVICE}" != "host" ]]; then
  echo "error: device=${DEVICE} unsupported in host runner (exploration: use device=host)" >&2
  exit 1
fi
if [[ "${METHOD}" != "lora_peft" ]]; then
  echo "error: method=${METHOD} not implemented (use lora_peft)" >&2
  exit 1
fi

# Paths relative to repo root
cd "${ROOT}"
[[ "${DATASET}" = /* ]] || DATASET="${ROOT}/${DATASET}"
[[ "${OUT}" = /* ]] || OUT="${ROOT}/${OUT}"
CACHE_DIR="${CACHE_DIR:-${ROOT}/cache_dir}"
MARKER="${MARKER:-XLLAMA-LORA-OK}"
PROMPT="${PROMPT:-xllama secret}"

mkdir -p "${OUT}"
VENV="${XLLAMA_TRAIN_VENV:-${HOST}/.venv-cpu312}"
PY="${VENV}/bin/python"

resolve_snapshot() {
  local org_model="$1"
  # HuggingFaceTB/SmolLM2-360M-Instruct → models--HuggingFaceTB--SmolLM2-360M-Instruct
  local safe="models--${org_model//\//--}"
  local snaps="${CACHE_DIR}/${safe}/snapshots"
  # A pinned revision is that snapshot or nothing.
  if [[ -n "${BASE_REVISION}" ]]; then
    local d="${snaps}/${BASE_REVISION}${BASE_SUBFOLDER:+/${BASE_SUBFOLDER}}"
    [[ -f "${d}/config.json" ]] && { echo "${d}"; return 0; }
    return 1
  fi
  if [[ -d "${snaps}" ]]; then
    local best="" newest=0 d m
    for d in "${snaps}"/*; do
      d="${d}${BASE_SUBFOLDER:+/${BASE_SUBFOLDER}}"
      [[ -f "${d}/config.json" ]] || continue
      [[ -e "${d}/model.safetensors" || -e "${d}/pytorch_model.bin" ]] || continue
      m=$(stat -c %Y "${d}" 2>/dev/null || stat -f %m "${d}")
      if (( m >= newest )); then newest=$m; best=$d; fi
    done
    [[ -n "${best}" ]] && { echo "${best}"; return 0; }
  fi
  return 1
}

if [[ -n "${BASE_DIR:-}" ]]; then
  [[ -f "${BASE_DIR}/config.json" ]] || { echo "error: BASE_DIR has no config.json: ${BASE_DIR}" >&2; exit 1; }
  HF_SNAPSHOT="$(cd "${BASE_DIR}" && pwd)"
else
  HF_SNAPSHOT="$(resolve_snapshot "${MODEL_ID}" || true)"
fi
if [[ -z "${HF_SNAPSHOT}" ]]; then
  echo "error: no local HF snapshot for ${MODEL_ID}${BASE_REVISION:+@${BASE_REVISION}}${BASE_SUBFOLDER:+/${BASE_SUBFOLDER}} under ${CACHE_DIR}" >&2
  exit 1
fi
BASE_SOURCE="hf:${MODEL_ID}@${BASE_REVISION:-$(basename "${HF_SNAPSHOT}")}${BASE_SUBFOLDER:+/${BASE_SUBFOLDER}}"
echo "==> job ${JOB_NAME}  base=${MODEL_ID}  snapshot=${HF_SNAPSHOT}"
echo "==> stages: prepare → train → export_adapter → merge → evaluate"

find_bin() {
  local name="$1" c found
  for c in \
    "${ROOT}/build/linux-test/bin/${name}" \
    "${ROOT}/build/linux-release/bin/${name}" \
    "${ROOT}/build/bin/${name}"; do
    [[ -x "${c}" ]] && { echo "${c}"; return 0; }
  done
  found=$(find "${ROOT}/build" -type f -name "${name}" -perm -111 2>/dev/null | head -1 || true)
  [[ -n "${found}" ]] && { echo "${found}"; return 0; }
  return 1
}

XLLAMA_CLI="$(find_bin xllama-cli || true)"
EXPORT_LORA="$(find_bin llama-export-lora || true)"
QUANTIZE_BIN="$(find_bin llama-quantize || true)"

if [[ -z "${XLLAMA_CLI}" ]]; then
  echo "error: xllama-cli not found under build/" >&2
  exit 1
fi

# Optional C++ validate (required for tool samples: the binary must render them)
if "${XLLAMA_CLI}" --validate-train-job "${JOB_JSON}" 2>/dev/null; then
  :
elif [[ "${DATASET_FORMAT}" == "tool_samples" ]]; then
  "${XLLAMA_CLI}" --validate-train-job "${JOB_JSON}" >&2 || true
  echo "error: the job does not validate" >&2
  exit 1
else
  echo "warn: xllama-cli --validate-train-job failed or binary old; continuing" >&2
fi

ensure_venv() {
  if ! command -v uv >/dev/null 2>&1; then
    echo "error: uv is required for the isolated CPU training profile (training/README.md)" >&2
    return 1
  fi
  if [[ -f "${VENV}/pyvenv.cfg" ]] &&
    grep -qiE '^include-system-site-packages[[:space:]]*=[[:space:]]*true' "${VENV}/pyvenv.cfg"; then
    echo "error: refusing training environment that inherits system packages: ${VENV}" >&2
    return 1
  fi
  if [[ ! -x "${PY}" ]]; then
    uv venv --python 3.12 "${VENV}" || return 1
  fi
  if ! "${PY}" -c 'import sys; assert sys.prefix != sys.base_prefix and sys.version_info[:2] == (3, 12)'; then
    echo "error: training requires an isolated Python 3.12 environment" >&2
    return 1
  fi
  uv pip sync --python "${PY}" --require-hashes --torch-backend cpu \
    --index-url https://pypi.org/simple "${HOST}/requirements-cpu-py312.lock" || return 1
  "${PY}" -c 'import torch, transformers, peft; assert torch.version.cuda is None' || return 1
}

ensure_export_lora() {
  if [[ -n "${EXPORT_LORA}" && -x "${EXPORT_LORA}" ]]; then return 0; fi
  echo "==> building llama-export-lora"
  local build_dir="${ROOT}/build/linux-release"
  [[ -f "${build_dir}/CMakeCache.txt" ]] || build_dir="${ROOT}/build"
  cmake --build "${build_dir}" --target llama-export-lora -j"$(nproc)"
  EXPORT_LORA="$(find_bin llama-export-lora || true)"
  [[ -n "${EXPORT_LORA}" ]] || { echo "error: llama-export-lora missing" >&2; exit 1; }
}

ADAPTER_DIR="${OUT}/adapter"
BASE_GGUF="${OUT}/base-f16.gguf"
ADAPTER_GGUF="${OUT}/adapter-lora.gguf"
MERGED_GGUF="${OUT}/merged-f16.gguf"
MERGED_Q4="${OUT}/merged-Q4_K_M.gguf"
RESULT_JSON="${OUT}/result.json"
STAGES=()

mark_stage() { STAGES+=("$1"); echo "==> stage: $1"; }

# --- prepare ---
mark_stage prepare
[[ -f "${DATASET}" ]] || { echo "error: dataset missing: ${DATASET}" >&2; exit 1; }
RENDERED="${OUT}/rendered.jsonl"
if [[ "${DATASET_FORMAT}" == "tool_samples" ]]; then
  # The samples become the token ids the console serves: the served GGUF's own
  # template and tokenizer, on the tool-proposal path (#1173).
  [[ -f "${SERVED_GGUF:-}" ]] || {
    echo "error: dataset_format tool_samples needs SERVED_GGUF=<the GGUF the console serves>" >&2
    exit 1
  }
  [[ -n "${BASE_ID}" ]] || { echo "error: dataset_format tool_samples needs base_id" >&2; exit 1; }
  echo "==> render ${DATASET} with ${SERVED_GGUF}"
  "${XLLAMA_CLI}" -m "${SERVED_GGUF}" --render-train-samples "${DATASET}" >"${RENDERED}"
fi

# --- train ---
RESUME_ARGS=()
[[ "${RESUME:-0}" == "1" ]] && RESUME_ARGS=(--resume)
if [[ "${SKIP_TRAIN:-0}" != "1" && "${DATASET_FORMAT}" == "tool_samples" ]]; then
  ensure_venv
  mark_stage train
  "${PY}" "${HOST}/train_lora.py" \
    --model "${HF_SNAPSHOT}" \
    --rendered "${RENDERED}" \
    --out "${ADAPTER_DIR}" \
    --epochs "${EPOCHS}" \
    --max-seq "${MAX_SEQ}" \
    --rank "${RANK}" \
    --alpha "${ALPHA}" \
    --seed "${SEED}" \
    --lr "${LR}" \
    ${TARGET_MODULES:+--target-modules "${TARGET_MODULES}"} \
    --holdout-fraction "${HOLDOUT}" \
    --early-stop-patience "${PATIENCE}" \
    --min-heldout-loss-decrease "${MIN_DECREASE}" \
    --checkpoint-steps "${CHECKPOINT_STEPS}" \
    "${RESUME_ARGS[@]}"
elif [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  ensure_venv
  mark_stage train
  "${PY}" "${HOST}/train_lora.py" \
    --model "${MODEL_ID}" \
    --cache-dir "${CACHE_DIR}" \
    --dataset "${DATASET}" \
    --out "${ADAPTER_DIR}" \
    --steps "${STEPS}" \
    --rank "${RANK}" \
    --alpha "${ALPHA}" \
    --seed "${SEED}" \
    --lr "${LR}"
else
  echo "==> SKIP_TRAIN=1"
  [[ -f "${ADAPTER_DIR}/adapter_model.safetensors" ]] || {
    echo "error: missing ${ADAPTER_DIR}/adapter_model.safetensors" >&2
    exit 1
  }
  mark_stage train
fi

# --- export + merge ---
if [[ "${SKIP_CONVERT:-0}" != "1" ]]; then
  ensure_venv
  ensure_export_lora
  mark_stage export_adapter
  if [[ "${DO_MERGE}" != "1" ]]; then
    echo "==> merge: false, the base is not converted"
  elif [[ ! -f "${BASE_GGUF}" ]]; then
    echo "==> convert base → GGUF f16"
    "${PY}" "${ROOT}/llama.cpp/convert_hf_to_gguf.py" "${HF_SNAPSHOT}" \
      --outfile "${BASE_GGUF}" --outtype f16
  else
    echo "==> reusing ${BASE_GGUF}"
  fi
  # Where the base came from, next to it: the console's in-app run records it
  # in the provenance of the model it trains (training\base-f16.json).
  [[ "${DO_MERGE}" != "1" ]] || python3 "${HOST}/trained_provenance.py" base \
    --source "${BASE_SOURCE} convert_hf_to_gguf f16" \
    --out "${BASE_GGUF%.gguf}.json"
  echo "==> convert LoRA → GGUF"
  "${PY}" "${ROOT}/llama.cpp/convert_lora_to_gguf.py" \
    --base "${HF_SNAPSHOT}" \
    --outfile "${ADAPTER_GGUF}" \
    --outtype f16 \
    "${ADAPTER_DIR}"

  if [[ "${DO_MERGE}" == "1" ]]; then
    mark_stage merge
    echo "==> merge → ${MERGED_GGUF}"
    "${EXPORT_LORA}" -m "${BASE_GGUF}" --lora "${ADAPTER_GGUF}" -o "${MERGED_GGUF}"
  fi

  if [[ "${DO_QUANT}" == "1" || "${QUANTIZE:-0}" == "1" ]]; then
    QUANTIZE_BIN="$(find_bin llama-quantize || true)"
    if [[ -n "${QUANTIZE_BIN}" && -f "${MERGED_GGUF}" ]]; then
      "${QUANTIZE_BIN}" "${MERGED_GGUF}" "${MERGED_Q4}" Q4_K_M
    fi
  fi
else
  echo "==> SKIP_CONVERT=1"
  mark_stage export_adapter
  [[ "${DO_MERGE}" != "1" || -f "${MERGED_GGUF}" ]] || {
    echo "error: missing ${MERGED_GGUF}" >&2
    exit 1
  }
  [[ "${DO_MERGE}" != "1" ]] || mark_stage merge
fi

# --- evaluate ---
AB_MODEL="${MERGED_GGUF}"
[[ -f "${MERGED_Q4}" && ( "${DO_QUANT}" == "1" || "${QUANTIZE:-0}" == "1" ) ]] && AB_MODEL="${MERGED_Q4}"
MERGED_HIT=0
BASE_HIT=0

if [[ "${SKIP_AB:-0}" != "1" && "${DO_MERGE}" == "1" ]]; then
  mark_stage evaluate
  run_gen() {
    local model="$1" label="$2"
    local log="${OUT}/ab-${label}.txt"
    echo "==> A/B ${label}: ${model}"
    set +e
    "${XLLAMA_CLI}" --chat --greedy -m "${model}" -p "${PROMPT}" -n 48 --temp 0 \
      >"${log}" 2>"${OUT}/ab-${label}.err"
    local rc=$?
    set -e
    cat "${log}"
    [[ ${rc} -eq 0 ]] || echo "warn: xllama-cli rc=${rc} (${label})" >&2
  }
  run_gen "${BASE_GGUF}" "base"
  run_gen "${AB_MODEL}" "merged"
  grep -q "${MARKER}" "${OUT}/ab-base.txt" && BASE_HIT=1 || true
  grep -q "${MARKER}" "${OUT}/ab-merged.txt" && MERGED_HIT=1 || true
  echo "======== A/B RESULT ========"
  echo "marker: ${MARKER}"
  echo "base   contains marker: ${BASE_HIT}"
  echo "merged contains marker: ${MERGED_HIT}"
else
  echo "==> SKIP_AB=1 or no merge"
  MERGED_HIT=1
fi

# --- result.json ---
stages_json=$(printf '%s\n' "${STAGES[@]:-}" | python3 -c 'import json,sys; print(json.dumps([l.strip() for l in sys.stdin if l.strip()]))')
success=0
[[ "${MERGED_HIT}" -eq 1 ]] && success=1
python3 - "${ROOT}" "${RESULT_JSON}" "${success}" "${ADAPTER_DIR}" "${MERGED_GGUF}" "${stages_json}" "${BASE_HIT}" "${MERGED_HIT}" "${MARKER}" "${DO_MERGE}" <<'PY'
import importlib.util
import json
import sys
from pathlib import Path

root, path, success, adapter, merged, stages, base_hit, merged_hit, marker, do_merge = sys.argv[1:11]
spec = importlib.util.spec_from_file_location(
    "redact_recorded_path", Path(root) / "scripts" / "redact_recorded_path.py"
)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)
full = mod.record_full_from_env()
adapter = mod.redact_recorded_path(adapter, record_full=full)
merged = mod.redact_recorded_path(merged, record_full=full)
doc = {
  "success": success == "1",
  "adapter_path": adapter,
  "merged_gguf_path": merged,
  "stages_completed": json.loads(stages),
  "eval": {
    "marker": marker,
    "base_hit": base_hit == "1",
    "merged_hit": merged_hit == "1",
  },
}
if do_merge != "1":
  # No merged model and no marker A/B: the adapter is the output, and the
  # trainer's held-out readings are the run's evidence when it kept any.
  doc["merged_gguf_path"] = None
  doc["eval"] = None
  metrics = Path(sys.argv[4]) / "metrics.json"
  if metrics.is_file():
    doc["heldout"] = json.loads(metrics.read_text()).get("heldout")
if success != "1":
  doc["error_msg"] = f"merged output missing marker {marker}"
Path(path).write_text(json.dumps(doc, indent=2) + "\n")
print(f"wrote {path}")
PY

if [[ "${success}" -ne 1 ]]; then
  echo "FAIL: merged missing ${MARKER}" >&2
  exit 1
fi
if [[ "${DO_MERGE}" != "1" ]]; then
  echo "PASS: adapter exported, no merged model to check"
elif [[ "${BASE_HIT}" -eq 0 ]]; then
  echo "PASS: merged has marker, base does not"
else
  echo "PASS (weak): merged has marker (base also hit)"
fi

# Publish: the console keeps trained models apart from the downloads, in
# LocalState\trained\<id>\ (model.gguf, provenance.json, .complete).
if [[ -f "${MERGED_GGUF}" ]]; then
  TRAINED_ID="$(printf '%s' "${JOB_NAME}" | tr '[:upper:]' '[:lower:]')"
  TRAINED_DIR="${OUT}/trained/${TRAINED_ID}"
  python3 "${HOST}/trained_provenance.py" model \
    --id "${TRAINED_ID}" \
    --display "${JOB_NAME} (trained on the host)" \
    --gguf "${MERGED_GGUF}" \
    --method lora_merged \
    --base-source "${BASE_SOURCE}" \
    --dataset "${DATASET}" \
    --out "${TRAINED_DIR}"
  printf '==> publish: upload to LocalState\\trained\\%s\\\n' "${TRAINED_ID}"
  printf '%s\n' "    ${MERGED_GGUF} as model.gguf" \
    "    ${TRAINED_DIR}/provenance.json" \
    "    an empty .complete, last"
elif [[ "${DATASET_FORMAT}" == "tool_samples" && -f "${ADAPTER_GGUF}" ]]; then
  # A runtime adapter: LocalState\trained\<id>\adapter.gguf on the catalogue
  # base it was trained for (#1076).
  TRAINED_ID="$(printf '%s' "${JOB_NAME}" | tr '[:upper:]' '[:lower:]')"
  TRAINED_DIR="${OUT}/trained/${TRAINED_ID}"
  mkdir -p "${TRAINED_DIR}"
  cp "${ADAPTER_GGUF}" "${TRAINED_DIR}/adapter.gguf"
  python3 "${HOST}/trained_provenance.py" model \
    --id "${TRAINED_ID}" \
    --display "${JOB_NAME} (LoRA on ${BASE_ID})" \
    --gguf "${TRAINED_DIR}/adapter.gguf" \
    --method lora_peft \
    --adapter \
    --base-id "${BASE_ID}" \
    --base-file "$(basename "${SERVED_GGUF}")" \
    --base-source "${BASE_SOURCE}" \
    --dataset "${DATASET}" \
    --out "${TRAINED_DIR}"
  printf '==> publish: upload %s to LocalState\\trained\\%s\\, an empty .complete last\n' \
    "${TRAINED_DIR}" "${TRAINED_ID}"
fi
exit 0
