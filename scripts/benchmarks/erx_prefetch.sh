#!/usr/bin/env bash
# 正反顺序筛选距离，随后轮换原程序、关闭预取和五种独立方案。
set -euo pipefail
cd "$(dirname "$0")/../.."
b=${1:-build/erx-trials}
out=${2:-results/erx/$(date +%Y-%m-%d_%H-%M-%S)_Beach_prefetch}
export OMP_PROC_BIND=close OMP_PLACES=${OMP_PLACES:-cores} LC_ALL=C
mkdir -p "$(dirname "$out")"
mkdir "$out"
echo "OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES" > "$out/environment.txt"
echo "Results in $(realpath "$out")"
"$b/erx_pipeline" "$b/d20.bin" "$out/ref" single > "$out/serial.csv"
for team in 6+2 7+1; do
    "$b/erx_prefetch" "$b/d20.bin" "$out/$team/screen-0" "$team" all > "$out/$team-screen.csv"
done
for team in 7+1 6+2; do
    mapfile -t cases < <(awk -F, '$3==1 {print $1}' "$out/$team-screen.csv" | tac)
    for name in "${cases[@]}"; do
        "$b/erx_prefetch" "$b/d20.bin" "$out/$team/screen-1" "$team" "$name" >> "$out/$team-reverse.csv"
    done
done
"${PYTHON:-.venv/bin/python}" python/test_speed/summarize_erx_prefetch.py "$out" --select
for i in {0..6}; do
    for team in 6+2 7+1; do
        dir="$out/$team/run-$i"
        mkdir "$dir"
        read -r -a names < "$out/$team/selection.txt"
        for j in "${!names[@]}"; do
            name=${names[(i*3+j)%7]}
            echo "$team $i $name" | tee -a "$out/order.txt"
            if [[ $name == original ]]; then
                "$b/erx_fused" "$b/d20.bin" "$dir" "$team" > "$dir/$name.csv"
                mv "$dir/$team" "$dir/original"
            else
                "$b/erx_prefetch" "$b/d20.bin" "$dir" "$team" "$name" > "$dir/$name.csv"
            fi
        done
    done
done
"${PYTHON:-.venv/bin/python}" python/test_speed/summarize_erx_prefetch.py "$out"
