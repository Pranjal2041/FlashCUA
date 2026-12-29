#!/usr/bin/env bash
# Reproducible real FlashCUA live server launcher for 4x Huawei Ascend 910C
# (live/server.py + live/session.py + live/wire.py with LIVE_TCP=1).
#
# Runs all winning lossless Ascend 910C flags in-process
# with vllm==0.34.0 + vllm-ascend==0.34.0rc1 (CANN 9.2.1, Kunpeng 920 aarch64).
#
# Usage:
#   LIVE_KEY=<secret> bash ascend910c/scripts/serve_live_ascend910c.sh
# Optional overrides:
#   RUN_DIR=/tmp/flashcua_npu/live_run
#   LIVE_DIR=<repo>/live
#   MODEL_DIR=/tmp/flashcua_npu/serving_model/Qwen4-35B-A3B-bf16-ril
#   LIVE_BIND=127.0.0.1 LIVE_PORT=9000
#   LIVE_MODE=smart|fast
#   VIT_CG_BUDGETS=220,510,920,2040
#   FOREGROUND=1   # exec in foreground instead of nohup background
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK_DIR=${WORK_DIR:-/tmp/flashcua_npu}
VENV_BIN=${VENV_BIN:-${WORK_DIR}/venv/bin}
LIVE_DIR=${LIVE_DIR:-${REPO_ROOT}/live}
RUN_DIR=${RUN_DIR:-${WORK_DIR}/live_run}
MODEL_DIR=${MODEL_DIR:-${WORK_DIR}/serving_model/Qwen4-35B-A3B-bf16-ril}
LABEL=${LABEL:-live_ascend910c_lossless}
FOREGROUND=${FOREGROUND:-0}

if [ ! -f "${LIVE_DIR}/server.py" ]; then
  echo "ERROR: ${LIVE_DIR}/server.py not found (set LIVE_DIR)" >&2
  exit 1
fi
if [ ! -d "${MODEL_DIR}" ]; then
  echo "ERROR: MODEL_DIR=${MODEL_DIR} not found" >&2
  exit 1
fi
if [ ! -x "${VENV_BIN}/python" ]; then
  echo "ERROR: ${VENV_BIN}/python not found (set VENV_BIN)" >&2
  exit 1
fi

mkdir -p "$RUN_DIR" "${WORK_DIR}/logs"
umask 077

# Never hardcode a secret key: use caller-provided LIVE_KEY, existing run key, or generate one.
if [ -z "${LIVE_KEY:-}" ]; then
  if [ -s "${RUN_DIR}/live.key" ]; then
    LIVE_KEY=$(cat "${RUN_DIR}/live.key")
  else
    LIVE_KEY=$("${VENV_BIN}/python" -c 'import secrets; print(secrets.token_hex(16))')
    printf '%s\n' "$LIVE_KEY" > "${RUN_DIR}/live.key"
    chmod 600 "${RUN_DIR}/live.key"
  fi
fi
export LIVE_TCP=1
export LIVE_BIND=${LIVE_BIND:-127.0.0.1}
export LIVE_PORT=${LIVE_PORT:-9000}
export LIVE_KEY
export LIVE_ASR=${LIVE_ASR:-0}
export PYTHONUNBUFFERED=1

# Write default Qwen4 options.json if absent (edit between sessions without restarting).
# LIVE_MODE=smart (default): official Qwen4 low-effort thinking + sampling + sliding full-res tail.
# LIVE_MODE=fast: reflex mode (effort=off, greedy) for ultra-low-latency aiming/reaction benchmarks.
LIVE_MODE=${LIVE_MODE:-smart}
if [ ! -f "${RUN_DIR}/options.json" ]; then
  if [ "$LIVE_MODE" = "fast" ]; then
    cat > "${RUN_DIR}/options.json" <<'JSON'
{"format":"qwen4","effort":"off","sizes":[[1280,736],[960,544]],"units":[1280,720],"dump":true,"prime":true,"shrink_ahead":true,"ban":false,"min_after_ms":45,"full_keep":40,"full_tail":8,"full":30000,"sampling":{"temperature":0.0}}
JSON
  else
    cat > "${RUN_DIR}/options.json" <<'JSON'
{"format":"qwen4","effort":"low","sizes":[[1280,736],[960,544]],"units":[1280,720],"dump":true,"prime":true,"shrink_ahead":true,"ban":false,"min_after_ms":45,"full_keep":24,"full_tail":6,"full":30000,"sampling":{"temperature":1.0,"top_p":0.95,"top_k":20}}
JSON
  fi
fi
rm -f "${RUN_DIR}/ready"
touch "${RUN_DIR}/go"

ulimit -c 0
export PATH="${VENV_BIN}:${PATH}"
[ -d /opt/conda/bin ] && export PATH="${PATH}:/opt/conda/bin"
_FCUA_LIB_DIRS=(
  /usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/lib
  /usr/local/Ascend/ascend-toolkit/latest/lib64
  /usr/local/Ascend/driver/lib64
  /usr/local/Ascend/driver/lib64/common
  /usr/local/Ascend/driver/lib64/driver
)
for _d in "${_FCUA_LIB_DIRS[@]}"; do
  [ -d "$_d" ] && LD_LIBRARY_PATH="${_d}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
done
export LD_LIBRARY_PATH
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/nnal/atb/set_env.sh
fi

export HF_HOME=${HF_HOME:-${WORK_DIR}/hf_home}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-${WORK_DIR}/vllm_cache_bf16_fullcg}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-${WORK_DIR}/inductor}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-${WORK_DIR}/torch_extensions}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-${WORK_DIR}/triton_cache}
export TMPDIR=${TMPDIR:-${WORK_DIR}/tmp}
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$TMPDIR"

# Ascend 910C runtime & HCCL flags (BS=64 + AIV avoids allreduceAicpuKernel overflow).
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-64}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
export HCCL_ALGO=${HCCL_ALGO:-level0:fullmesh}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export VLLM_TORCH_NUM_THREADS=${VLLM_TORCH_NUM_THREADS:-1}

# Lossless Ascend 910C optimization flags (all env-var-gated, bit-exact).
export VLLM_DRAFT_VOCAB=${VLLM_DRAFT_VOCAB:-98304}
export VLLM_GREEDY_VERIFY=${VLLM_GREEDY_VERIFY:-1}
export VLLM_MTP_SKIP_TOPK=${VLLM_MTP_SKIP_TOPK:-1}
export VLLM_ORJSON_ROUTE=${VLLM_ORJSON_ROUTE:-1}
export VLLM_CV2_IMAGE_DECODE=${VLLM_CV2_IMAGE_DECODE:-1}
export VLLM_RAW_FRAME_STORE=${VLLM_RAW_FRAME_STORE:-8}
export VLLM_SKIP_IDENTITY_RESIZE=${VLLM_SKIP_IDENTITY_RESIZE:-1}
export VLLM_FAST_QSA_META=${VLLM_FAST_QSA_META:-1}
export VLLM_FAST_VIT_PREPROC=${VLLM_FAST_VIT_PREPROC:-1}
export VLLM_SKIP_ENC_CU_SYNC=${VLLM_SKIP_ENC_CU_SYNC:-1}
export VLLM_FAST_HC=${VLLM_FAST_HC:-prefill_triton}
export VLLM_FAST_HC_KEEP_PAD=${VLLM_FAST_HC_KEEP_PAD:-1}
export VLLM_FAST_GDN_PREFILL=${VLLM_FAST_GDN_PREFILL:-1}
export VLLM_FAST_GDN_TRITON_O=${VLLM_FAST_GDN_TRITON_O:-1}
export VLLM_FAST_GDN_GATING=${VLLM_FAST_GDN_GATING:-1}
export VLLM_QSA_HEAD256_PREFILL_MODE=${VLLM_QSA_HEAD256_PREFILL_MODE:-dense}
export VLLM_QSA_HEAD256_PREFILL_FIA=${VLLM_QSA_HEAD256_PREFILL_FIA:-0}
export VLLM_QSA_SKIP_UNUSED_PLAN=${VLLM_QSA_SKIP_UNUSED_PLAN:-1}
export VLLM_QSA_SKIP_ZERO_OUT=${VLLM_QSA_SKIP_ZERO_OUT:-1}
export VLLM_QSA_HOIST_PREFIX=${VLLM_QSA_HOIST_PREFIX:-1}
export VLLM_FUSED_GDN_VERIFY=${VLLM_FUSED_GDN_VERIFY:-1}
export VLLM_FAST_MM_MERGE=${VLLM_FAST_MM_MERGE:-1}
export VLLM_FAST_COW_COPY=${VLLM_FAST_COW_COPY:-1}
export VLLM_COW_SPLIT=${VLLM_COW_SPLIT:-0}
export VLLM_ONE_PASS_PREFILL=${VLLM_ONE_PASS_PREFILL:-smart}
export VLLM_ONE_PASS_SMART_MAX_TOKENS=${VLLM_ONE_PASS_SMART_MAX_TOKENS:-512}
export VLLM_PLE_INTERNAL_CHECKPOINTS=${VLLM_PLE_INTERNAL_CHECKPOINTS:-1}
export VLLM_PLE_CKPT_DEBUG=${VLLM_PLE_CKPT_DEBUG:-0}
export VLLM_DEEPINFER_GC_FREEZE=${VLLM_DEEPINFER_GC_FREEZE:-1}
export VLLM_DEEPINFER_NPU_FLAGS=${VLLM_DEEPINFER_NPU_FLAGS:-1}
export VLLM_MANUAL_CPU_BIND=${VLLM_MANUAL_CPU_BIND:-1}
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-1}
export VLLM_QSA_NOSYNC=${VLLM_QSA_NOSYNC:-1}
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_FAST_PIL_MM=${VLLM_FAST_PIL_MM:-1}
export VLLM_FAST_PIL_CHW=${VLLM_FAST_PIL_CHW:-1}
export VLLM_FAST_IMG_ONLY_HF=${VLLM_FAST_IMG_ONLY_HF:-1}
export VLLM_FAST_SEG_TOK=${VLLM_FAST_SEG_TOK:-1}
export VLLM_QSA_FAST_PREFILL_KERNELS=${VLLM_QSA_FAST_PREFILL_KERNELS:-1}
export VLLM_GDN_PREFILL_GRAPH=${VLLM_GDN_PREFILL_GRAPH:-1}
export VLLM_GDN_GRAPH_MAX_T=${VLLM_GDN_GRAPH_MAX_T:-1024}
export VLLM_GDN_GRAPH_MAX_ENTRIES=${VLLM_GDN_GRAPH_MAX_ENTRIES:-16}
export VLLM_GDN_GRAPH_DEBUG=${VLLM_GDN_GRAPH_DEBUG:-0}
export VLLM_QSA_FAST_DECODE_GATHER=${VLLM_QSA_FAST_DECODE_GATHER:-1}
export VLLM_FAST_NGRAM_INDEX=${VLLM_FAST_NGRAM_INDEX:-1}
export VLLM_FAST_VIT_PATCHIFY_AFFINE=${VLLM_FAST_VIT_PATCHIFY_AFFINE:-1}
export VLLM_FAST_VIT_PATCHIFY_AFFINE_PIDS=${VLLM_FAST_VIT_PATCHIFY_AFFINE_PIDS:-96}

TP_SIZE=${TP_SIZE:-4}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.82}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-36864}
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-4096}
MTP_N=${MTP_N:-2}
CUDAGRAPH_MODE=${CUDAGRAPH_MODE:-FULL_AND_PIECEWISE}
VIT_CG_BUDGETS=${VIT_CG_BUDGETS:-220,510,920,2040}
PREFILL_CG_SIZES=${PREFILL_CG_SIZES:-32,64,96,128,160,192,256,512,960,1024,1280,2048,2112,2176,2240,2304,2560,3200,3328,4096}
MAX_PREFILL_CG=${MAX_PREFILL_CG:-4096}
MM_CACHE_TYPE=${MM_CACHE_TYPE:-shm}
MM_HASHER=${MM_HASHER:-sha256}

COMP_JSON=$(CUDAGRAPH_MODE="$CUDAGRAPH_MODE" VIT_CG_BUDGETS="$VIT_CG_BUDGETS" PREFILL_CG_SIZES="$PREFILL_CG_SIZES" MAX_PREFILL_CG="$MAX_PREFILL_CG" "${VENV_BIN}/python" -c '
import json, os
d = {
    "cudagraph_mode": os.environ["CUDAGRAPH_MODE"],
    "cudagraph_mm_encoder": True,
    "encoder_cudagraph_token_budgets": [int(x) for x in os.environ["VIT_CG_BUDGETS"].split(",") if x],
    "encoder_cudagraph_max_vision_items_per_batch": 1,
    "prefill_cudagraph_capture_token_sizes": [int(x) for x in os.environ["PREFILL_CG_SIZES"].split(",") if x],
    "max_prefill_cudagraph_capture_tokens": int(os.environ["MAX_PREFILL_CG"]),
}
print(json.dumps(d))
')

ARGS=(
  "${VENV_BIN}/python" "${LIVE_DIR}/server.py" "$RUN_DIR"
  --model "$MODEL_DIR"
  --served-model-name qwen4
  --tensor-parallel-size "$TP_SIZE"
  --dtype bfloat16
  --trust-remote-code
  --tokenizer-mode hf
  --limit-mm-per-prompt '{"image":64}'
  --mm-processor-cache-type "$MM_CACHE_TYPE"
  --mm-hasher-algorithm "$MM_HASHER"
  --max-num-seqs 1
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS"
  --prefix-match-unit 64
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --engram-config '{"cpu_offload": false}'
  --additional-config '{"gdn_internal_prefill_checkpoints":true}'
  --compilation-config "$COMP_JSON"
)
if [ "$MTP_N" != "0" ]; then
  SPEC_JSON=$(MTP_N="$MTP_N" "${VENV_BIN}/python" -c 'import json,os; print(json.dumps({"method":"mtp","num_speculative_tokens":int(os.environ["MTP_N"]),"use_local_argmax_reduction":True}))')
  ARGS+=(--speculative-config "$SPEC_JSON")
fi
if [ -n "${EXTRA_ARGS:-}" ]; then
  read -r -a EA <<< "$EXTRA_ARGS"
  ARGS+=("${EA[@]}")
fi

if [ "$FOREGROUND" = "1" ]; then
  echo "=== Starting $LABEL in foreground on ${LIVE_BIND}:${LIVE_PORT} (run_dir=$RUN_DIR) ===" >&2
  exec "${ARGS[@]}"
fi

LOG="${WORK_DIR}/logs/${LABEL}.log"
echo "=== Launching $LABEL on ${LIVE_BIND}:${LIVE_PORT} (run_dir=$RUN_DIR) ===" > "$LOG"
echo "ENV: TP=$TP_SIZE MTP=$MTP_N DRAFT_VOCAB=$VLLM_DRAFT_VOCAB GDN_MAX_T=$VLLM_GDN_GRAPH_MAX_T GDN_MAX_ENTRIES=$VLLM_GDN_GRAPH_MAX_ENTRIES VIT_CG=$VIT_CG_BUDGETS" >> "$LOG"
echo "CMD: ${ARGS[*]}" >> "$LOG"
nohup "${ARGS[@]}" >> "$LOG" 2>&1 < /dev/null &
echo $! > "${WORK_DIR}/live_server.pid"
echo "Launched $LABEL PID $(cat "${WORK_DIR}/live_server.pid"), bind=${LIVE_BIND}:${LIVE_PORT}, run_dir=$RUN_DIR, log=$LOG"
