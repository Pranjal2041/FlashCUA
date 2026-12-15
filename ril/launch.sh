#!/usr/bin/env bash
# Detached Modal launches (survive the session): ril/launch.sh <log> <ONLY list> [pear]
cd /data/user_data/pranjala/ultra_fast_vllm
export MODAL_PROFILE=base10infra MODAL_ENVIRONMENT=pranjal-base10-infra-grant TURNS=40
if [ "${3:-}" = pear ]; then
  ONLY="$2" .modal_venv/bin/modal run pear_run/modal_pear.py::main > "$1" 2>&1
else
  RIL_ONLY="$2" .modal_venv/bin/modal run ril/modal_ril.py::main > "$1" 2>&1
fi
echo "run rc=$?" >> "$1"
