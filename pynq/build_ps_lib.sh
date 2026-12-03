#!/usr/bin/env bash
# Compile V3.0 ("RTD6") Hardware-Autonomous C++/NEON+OpenMP Runtime on PYNQ-ZU15EG
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
g++ -O3 -ffast-math -fno-math-errno -shared -fPIC -std=c++17 -fopenmp -pthread -march=armv8-a+simd \
    "${SCRIPT_DIR}/rtdetr_ps_runtime.cpp" \
    -o "${SCRIPT_DIR}/lib_rtdetr_ps.so"
echo "[OK] Built ${SCRIPT_DIR}/lib_rtdetr_ps.so (V3.0 'RTD6' ARM64 NEON+OpenMP + N=3 Ring-Buffer Pipe)"
