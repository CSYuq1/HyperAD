#!/usr/bin/env bash
# 逐进程轮换 B16 原版与 B–G 校准器。保留 452 个位置，分离吞吐、延迟和事件采集。
set -euo pipefail
cd "$(dirname "$0")/../.."
bin=${1:-build/presets/erx-cache}
out=${2:-results/erx/$(date +%Y-%m-%d_%H-%M-%S)_Beach_normalization}
scan=${3:-build/erx-trials/d20.bin}
places="{4},{5},{6},{7},{0},{1},{2},{3}"
export OMP_PROC_BIND=close OMP_PLACES="${OMP_PLACES:-$places}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
realpath "$out"
{
    echo "OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"
    lscpu -e=CPU,CORE
    sha256sum "$bin/erx_ema" "$bin/erx_normalization" "$scan" data/beach_dataset/beach_mask.npy
} > "$out/environment.txt"
names=(A B C D E F G)
for r in "${!names[@]}"; do
    dir="$out/run-$r"
    for j in "${!names[@]}"; do
        name=${names[(r*3+j)%7]}
        echo "$r $name" | tee -a "$out/order.txt"
        if [[ $name == A ]]; then
            "$bin/erx_ema" "$scan" "$dir" B 16
            mv "$dir/B16" "$dir/A"
        else
            "$bin/erx_normalization" "$scan" "$dir" "$name"
        fi
    done
done
# 同一实验可执行文件中的 A 也应复现原版，仅作校验，不混入原始基准。
"$bin/erx_normalization" "$scan" "$out/control" A
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$out/mpl" .venv/bin/python python/test_speed/summarize_erx_normalization.py "$out" "$scan"
