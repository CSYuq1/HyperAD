#!/usr/bin/env bash
# 原融合版和十组等分配置轮换顺序交错回放。每个进程只跑一种方案，不重新构建。
set -euo pipefail
cd "$(dirname "$0")/../.."
b=${1:-build/erx-trials}
out=${2:-results/erx/$(date +%Y-%m-%d_%H-%M-%S)_Beach_fused}
export OMP_PROC_BIND=close OMP_PLACES=${OMP_PLACES:-cores}
mkdir -p "$(dirname "$out")"
mkdir "$out"
echo "Results in $(realpath "$out")"
echo "OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES" > "$out/environment.txt"
mkdir "$out/ref"
"$b/erx_pipeline" "$b/d20.bin" "$out/ref" single > "$out/ref/single.csv"
names=(fused 4+1 5+1 4+2 6+1 5+2 4+3 7+1 6+2 5+3 4+4)
for i in "${!names[@]}"; do
    dir="$out/run-$i"
    mkdir "$dir"
    for j in "${!names[@]}"; do
        name=${names[(i*5+j)%11]}
        exe=erx_fused
        if [[ $name == fused ]]; then exe=erx_local41; fi
        echo "$i $name" | tee -a "$out/order.txt"
        "$b/$exe" "$b/d20.bin" "$dir" "$name" > "$dir/$name.csv"
    done
done
