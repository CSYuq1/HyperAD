#!/usr/bin/env bash
# Beach 全幅顺序回放，前八个 OpenMP 位置分属不同物理核，最后一个共享 CPU 3。
set -euo pipefail
cd "$(dirname "$0")/../.."
bin=${1:-build/presets/erx-cache}
out=${2:-results/erx/$(date +%Y-%m-%d_%H-%M-%S)_Beach_ema_stream}
scan=${3:-build/erx-trials/d20.bin}
places="{4},{5},{6},{7},{0},{1},{2},{3},{11}"
export OMP_PROC_BIND=close OMP_PLACES="${OMP_PLACES:-$places}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
echo "$(realpath "$out")"
{
    echo "OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"
    lscpu -e=CPU,CORE
    sha256sum "$bin/erx_fused" "$bin/erx_ema" "$scan"
} > "$out/environment.txt"
"$bin/erx_fused" "$scan" "$out" 6+2 | tee "$out/base.log"
"$bin/erx_ema" "$scan" "$out" all | tee "$out/variants.log"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python python/test_speed/summarize_erx_ema.py "$out" "$scan"
