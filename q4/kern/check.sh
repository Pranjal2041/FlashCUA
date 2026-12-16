#!/usr/bin/env bash
# compile the kernels here (no GPU): syntax, registers, spills
cd "$(dirname "$0")"; NV=../../.venv/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc
for f in ${@:-mk.cu}; do $NV -O3 -std=c++20 -c $FLAGS -Xptxas -v -gencode arch=compute_103a,code=sm_103a -I. $f -o /tmp/claude-2710891/-data-user-data-pranjala-ultra-fast-vllm/827c9458-9fd9-459b-be6a-44e7d6c36e23/scratchpad/$f.o 2>&1 | grep -v "^$\|Function properties\|Compile time\|^ptxas info    : (C" | c++filt | cut -c1-200; done
