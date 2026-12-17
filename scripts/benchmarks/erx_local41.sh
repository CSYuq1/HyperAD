#!/usr/bin/env bash
# 四组按平衡顺序交错回放。每个进程只跑一种方案，不重新构建。
set -euo pipefail
cd "$(dirname "$0")/../.."
b=${1:-build/erx-trials}
out=${2:-results/erx/$(date +%Y-%m-%d_%H-%M-%S)_Beach_local41}
export OMP_PROC_BIND=close OMP_PLACES=${OMP_PLACES:-cores}
mkdir -p "$(dirname "$out")"
mkdir "$out"
echo "Results in $(realpath "$out")"
echo "OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES" > "$out/environment.txt"
mkdir "$out/ref"
"$b/erx_pipeline" "$b/d20.bin" "$out/ref" single > "$out/ref/single.csv"
names=(local_4+1 control fused balanced)
for i in {0..11}; do
    dir="$out/run-$i"
    mkdir "$dir"
    for offset in 0 1 3 2; do
        name=${names[(i+offset)%4]}
        exe=erx_local41
        if [[ $name == local_4+1 ]]; then exe=erx_hybrid; fi
        echo "$i $name" | tee -a "$out/order.txt"
        "$b/$exe" "$b/d20.bin" "$dir" "$name" > "$dir/$name.csv"
    done
done
