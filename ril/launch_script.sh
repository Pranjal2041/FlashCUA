#!/usr/bin/env bash
# ril/launch_script.sh <log> <script.py> ["args"]: a measurement script on a Modal B300, detached
cd /data/user_data/pranjala/ultra_fast_vllm
export MODAL_PROFILE=base10infra MODAL_ENVIRONMENT=pranjal-base10-infra-grant
.modal_venv/bin/modal run ril/modal_ril.py::script --path "$2" --args "${3:-}" > "$1" 2>&1
echo "run rc=$?" >> "$1"
