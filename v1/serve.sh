#!/usr/bin/env bash
# v1 serving: Qwen4-35B-A3B in NVFP4 on one Modal B300, with our decode megakernel, at the pinned version.
#
#   v1/serve.sh            start the server; prints its URL and key; Ctrl-C stops it and the GPU
#   v1/serve.sh bench      measure it again (120 recorded steps) and compare with v1/baseline.json
#   v1/serve.sh ask        send one recorded step to the running server
#   v1/serve.sh stop       stop a v1 server left running
#
# HOURS=2 (default): the server stops by itself after this long.
# The code is the git tag v1-serving of this repository and of vllm/ (branch rt-qwen4), never the working files.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; TAG="${V1_TAG:-v1-serving}"
export MODAL_PROFILE="${MODAL_PROFILE:-base10infra}" MODAL_ENVIRONMENT="${MODAL_ENVIRONMENT:-pranjal-base10-infra-grant}"
MODAL="$ROOT/.modal_venv/bin/modal"; PY="$ROOT/.modal_venv/bin/python"

# the pinned sources, unpacked once per pair of commits
A="$(git -C "$ROOT" rev-parse --short "$TAG^{commit}")"; B="$(git -C "$ROOT/vllm" rev-parse --short "$TAG^{commit}")"
SRC="$ROOT/v1/.build/$A-$B"
if [ ! -f "$SRC/.ok" ]; then
  rm -rf "$SRC"; mkdir -p "$SRC/vllm_patch"
  git -C "$ROOT" archive "$TAG" v1 ril q4/kern | tar -x -C "$SRC"
  # the image has the vLLM wheel of this commit; the files changed since are laid over it
  BASE="$(cat "$SRC/v1/VLLM_BASE")"
  git -C "$ROOT/vllm" diff --name-only --diff-filter=d "$BASE" "$TAG" -- vllm > "$SRC/changed"
  git -C "$ROOT/vllm" archive "$TAG" $(cat "$SRC/changed") | tar -x -C "$SRC/vllm_patch"
  touch "$SRC/.ok"
fi
export V1_SRC="$SRC" V1_ROOT="$ROOT" HOURS="${HOURS:-2}"

case "${1:-serve}" in
  serve) exec "$MODAL" run "$SRC/v1/modal_v1.py::serve" ;;
  bench) exec "$MODAL" run "$SRC/v1/modal_v1.py::bench" ;;
  ask)   exec "$PY" "$SRC/v1/ask.py" "$ROOT" ;;
  stop)  ids="$("$MODAL" app list --json | "$PY" -c "import json,sys; print(*[a['app_id'] for a in json.load(sys.stdin) if a['description']=='rt-v1' and a['state']!='stopped'])")"
         for i in $ids; do "$MODAL" app stop -y "$i"; done; rm -f "$ROOT/v1/.endpoint"; echo "stopped: ${ids:-nothing was running}" ;;
  *)     sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
