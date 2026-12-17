#!/usr/bin/env bash
# B16 和五种汇合策略、SMT 自旋对照轮换顺序，每次启动独立进程。
set -euo pipefail
cd "$(dirname "$0")/../.."
bin=${1:-build/presets/erx-cache}
out=${2:-results/erx/$(date +%Y-%m-%d_%H-%M-%S)_Beach_join}
scan=${3:-build/erx-trials/d20.bin}
places="{4},{5},{6},{7},{0},{1},{2},{3},{11}"
export OMP_PROC_BIND=close OMP_PLACES="${OMP_PLACES:-$places}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
realpath "$out"
{
    echo "OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"
    lscpu -e=CPU,CORE
    sha256sum "$bin/erx_ema" "$bin/erx_join" "$scan"
} > "$out/environment.txt"
names=(B16 A B C D E spin)
for r in "${!names[@]}"; do
    dir="$out/run-$r"
    for j in "${!names[@]}"; do
        name=${names[(r*3+j)%7]}
        echo "$r $name" | tee -a "$out/order.txt"
        if [[ $name == B16 ]]; then
            "$bin/erx_ema" "$scan" "$dir" B 16
        else
            "$bin/erx_join" "$scan" "$dir" "$name"
        fi
    done
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python python/test_speed/summarize_erx_join.py "$out" "$scan"
