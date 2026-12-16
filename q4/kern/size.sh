#!/usr/bin/env bash
# code bytes of the kernel for T = 6, whole and without each operation's prologue (S="-D.." extra flags)
cd "$(dirname "$0")"; B=../../.venv/lib/python3.12/site-packages/nvidia/cu13/bin; O=/tmp/claude-2710891/-data-user-data-pranjala-ultra-fast-vllm/827c9458-9fd9-459b-be6a-44e7d6c36e23/scratchpad/sz; mkdir -p $O
one() { $B/nvcc -O3 -std=c++20 -cubin '-DQ4K_TS=C(6)' -gencode arch=compute_103a,code=sm_103a -I. $1 -o $O/$2.cubin 2>/dev/null; readelf -S -W $O/$2.cubin 2>/dev/null | awk '/ \.text\./ {print strtonum("0x" $(NF-5))}' | tail -1; }
all=$(one mk.cu all); echo "all $all"
[ "$1" = "-a" ] && for k in HCD HCU INP GDN OUT RTR SH2 TOP EX1 EX2; do sed "s/^          case $k: p\..*$/          case $k: break;/" mk.cu > v_$k.cu; (n=$(one v_$k.cu $k); echo "$k prologue $((all - n))"; rm v_$k.cu) & done; wait
if [ "$1" = "-a" ]; then sed 's/^      epilogue<T>(a, sm, c, warp, lane, launch, acc);$//' mk.cu > v_epi.cu; n=$(one v_epi.cu epi); echo "epilogue $((all - n))"; rm v_epi.cu; fi
