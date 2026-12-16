#!/usr/bin/env bash
# q4/launch.sh <log> <name,name,...>   (run with setsid nohup ... &)
cd /data/user_data/pranjala/ultra_fast_vllm
export MODAL_PROFILE=base10infra MODAL_ENVIRONMENT=pranjal-base10-infra-grant Q4_ONLY="$2"
.modal_venv/bin/modal run q4/modal_q4.py > "$1" 2>&1
echo "run rc=$?" >> "$1"
