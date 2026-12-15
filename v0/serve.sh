#!/usr/bin/env bash
# v0 serving: RIL Qwen3.8-27B (no-think) in NVFP4 on one Modal B300, at the pinned baseline.
#
#   v0/serve.sh            start the server; prints its URL and key; Ctrl-C stops it and the GPU
#   v0/serve.sh bench      measure the baseline again (120 recorded steps) and compare with v0/baseline.json
#   v0/serve.sh ask        send one recorded step to the running server
#   v0/serve.sh stop       stop a v0 server left running
#
# HOURS=2 (default): the server stops by itself after this long.
# The code is the git tag v0-serving of this repository and of vllm/, never the working files.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; TAG="${V0_TAG:-v0-serving}"
export MODAL_PROFILE="${MODAL_PROFILE:-base10infra}" MODAL_ENVIRONMENT="${MODAL_ENVIRONMENT:-pranjal-base10-infra-grant}"
MODAL="$ROOT/.modal_venv/bin/modal"; PY="$ROOT/.modal_venv/bin/python"

# the pinned sources, unpacked once per pair of commits
A="$(git -C "$ROOT" rev-parse --short "$TAG^{commit}")"; B="$(git -C "$ROOT/vllm" rev-parse --short "$TAG^{commit}")"
SRC="$ROOT/v0/.build/$A-$B"
if [ ! -f "$SRC/.ok" ]; then
  rm -rf "$SRC"; mkdir -p "$SRC/vllm_patch"
  git -C "$ROOT" archive "$TAG" v0 ril pear_run/pear/pear | tar -x -C "$SRC"
  # the image is built from the kit, whose vLLM is this commit; the files changed since are laid over it
  BASE="$(cat "$SRC/v0/VLLM_BASE")"
  git -C "$ROOT/vllm" diff --name-only --diff-filter=d "$BASE" "$TAG" -- vllm | grep '\.py$' > "$SRC/changed"
  git -C "$ROOT/vllm" archive "$TAG" $(cat "$SRC/changed") | tar -x -C "$SRC/vllm_patch"
  (cd "$ROOT" && sha256sum --quiet -c "$SRC/v0/KIT.sha256") || { echo "kit/ is not the one v0 was built with"; exit 1; }
  touch "$SRC/.ok"
fi
export V0_SRC="$SRC" V0_ROOT="$ROOT" HOURS="${HOURS:-2}"

case "${1:-serve}" in
  serve) exec "$MODAL" run "$SRC/v0/modal_v0.py::serve" ;;
  bench) exec "$MODAL" run "$SRC/v0/modal_v0.py::bench" ;;
  ask)   exec "$PY" "$SRC/v0/ask.py" "$ROOT" ;;
  stop)  ids="$("$MODAL" app list --json | "$PY" -c "import json,sys; print(*[a['app_id'] for a in json.load(sys.stdin) if a['description']=='rt-v0' and a['state']!='stopped'])")"
         for i in $ids; do "$MODAL" app stop -y "$i"; done; rm -f "$ROOT/v0/.endpoint"; echo "stopped: ${ids:-nothing was running}" ;;
  *)     sed -n '2,12p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
