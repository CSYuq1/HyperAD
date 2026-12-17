#!/usr/bin/env bash
# 复用 B16 获取归一化前后两份输出，只改临时回放副本的末位标志。
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:-results/erx/$(date +%Y-%m-%d_%H-%M-%S)_Beach_edge}
build=${2:-build/presets/erx-cache}
scan=${3:-build/erx-trials/d20.bin}
mkdir -p "$out"
out=$(realpath "$out")
echo "$out"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/distance.bin"; rmdir "$tmp"' EXIT
export OMP_PROC_BIND=close OMP_PLACES="${OMP_PLACES:-cores}" OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$out/mpl"
cp --reflink=auto "$scan" "$tmp/distance.bin"
.venv/bin/python - "$tmp/distance.bin" <<'PY'
import sys
with open(sys.argv[1],"r+b") as f:
    header=f.readline()
    if not header.endswith(b" 1\n"):
        raise ValueError(header)
    f.seek(len(header)-2)
    f.write(b"0")
PY
"$build/erx_ema" "$scan" "$out/normalized" B 16 > "$out/normalized.log"
"$build/erx_ema" "$tmp/distance.bin" "$out/distance" B 16 > "$out/distance.log"
.venv/bin/python python/test_speed/diagnose_beach_edge.py "$out" "$scan" "$build/cpp/src/erx/aot/aot_d20.hpp" | tee "$out/checks.txt"
