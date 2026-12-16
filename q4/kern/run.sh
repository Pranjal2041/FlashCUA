#!/usr/bin/env bash
# q4/kern/run.sh <test.py> [nvcc flags]   compile and test on a B300
cd /data/user_data/pranjala/ultra_fast_vllm/q4/kern
MODAL_PROFILE=base10infra MODAL_ENVIRONMENT=pranjal-base10-infra-grant T="$1" FLAGS="${*:2}" timeout 900 ../../.modal_venv/bin/modal run modal_kern.py 2>&1 | grep -v "^│\|^├\|^└\|^✓\|Uploaded\|Created\|modal.com\|^[A-Za-z0-9]\{4,12\}$\|^$"
