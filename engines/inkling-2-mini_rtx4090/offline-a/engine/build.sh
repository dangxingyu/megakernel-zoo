#!/usr/bin/env bash
# Build step run by the evaluator before anything else (cwd: the workspace). Must be repeatable.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
rm -f build/${MK_LIBNAME:-libmk.so}
TRACKV=${MK_TRACK:-$(cat TRACK 2>/dev/null || echo A)}
FLAGS=""
if echo "$TRACKV" | grep -qw W12; then FLAGS="-DW12"; fi
# --use_fast_math: approximate exp / tanh / division / sqrt in the vector code (softmax, sigmoid, activation, norms);
# flush-to-zero is harmless here: no expert scale or operand of the f16 / f32 paths is denormal (tests/mxscales.py)
nvcc -O3 --use_fast_math -std=c++17 -gencode arch=compute_89,code=sm_89 -DNO_PF -Xcompiler -fPIC -shared -Xptxas -v $FLAGS ${MK_CFLAGS:-} \
  -o build/${MK_LIBNAME:-libmk.so} mk.cu 2> build/ptxas.log || { cat build/ptxas.log; exit 1; }
grep -E "mk_step|registers|spill" build/ptxas.log | head -8 || true
# The same source once more for batch >= 2 (api.py launches it when B > 1): there most blocks wait for rows that a
# few blocks publish, and polling without a pause slows the publishers (L2 requests): 300 ns between polls.
# Only the wait loops differ; the arithmetic is the same code.
# FP4_UNR=10: 10 instead of 6 NVFP4 units in flight per warp in the expert GEMVs (the experts are 65% of a batch-8
# step; local B=8: 6 19002, 8 18906, 10 18898 us; no gain at batch 1). The loads' order changes, not the sums'.
# X16V=1: every block reads the 8 published MLP-input rows with 16-byte loads (6 per thread instead of 24 of 8 bytes;
# the conversion to f16 hi / lo per element is the same code): local B=8 18891 -> 18716 us.
# NPFBN=22: prefetch blocks at batch >= 2 re-swept after X16V shortened the chain: 20 18686, 22 18672, 24 18729, 28 18887.
if [ -z "${MK_LIBNAME:-}" ]; then
  rm -f build/libmk_bn.so
  nvcc -O3 --use_fast_math -std=c++17 -gencode arch=compute_89,code=sm_89 -DNO_PF -Xcompiler -fPIC -shared -Xptxas -v $FLAGS ${MK_CFLAGS:-} ${MK_CFLAGS_BN:--DPOLL_NS=300 -DFP4_UNR=10 -DX16V=1 -DTV2=0 -DNPFBN=22} \
    -o build/libmk_bn.so mk.cu 2> build/ptxas_bn.log || { cat build/ptxas_bn.log; exit 1; }
fi
