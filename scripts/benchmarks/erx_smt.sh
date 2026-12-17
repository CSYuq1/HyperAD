#!/usr/bin/env bash
# 7800X3D 单进程轮换实验。OpenMP 线程顺序为评分组在前、投影组在后。
set -euo pipefail
cd "$(dirname "$0")/../.."
b=${1:-build/erx-trials}
out=${2:-results/erx/$(date +%Y-%m-%d_%H-%M-%S)_Beach_smt}
export OMP_PROC_BIND=close LC_ALL=C
unset GOMP_CPU_AFFINITY KMP_AFFINITY
for i in {0..7}; do
    [[ $(cat "/sys/devices/system/cpu/cpu$i/topology/thread_siblings_list") == "$i,$((i+8))" ]] ||
        { echo "Expected sibling pairs i and i+8" >&2; exit 1; }
done
mkdir -p "$(dirname "$out")"
mkdir "$out"
echo "Results in $(realpath "$out")"
# 明列每个线程的逻辑 CPU。同类优先时 13+3 仍有一个核必须混合。
cat > "$out/layouts.txt" <<'MAP'
6+2-base 4 5 6 7 0 1 2 3
7+1-base 4 5 6 7 0 1 2 3
6+2 4 5 6 7 0 1 2 3
7+1 4 5 6 7 0 1 2 3
8+2 4 5 6 7 0 1 2 3 14 15
10+2 4 5 6 7 0 1 2 3 14 15 8 9
12+2 4 5 6 7 0 1 2 3 14 15 8 9 10 11
14+1 4 5 6 7 0 1 2 3 13 14 15 8 9 10 11
14+2-same 4 12 5 6 7 0 1 2 3 13 14 15 8 9 10 11
14+2-mix 4 5 12 13 6 7 0 1 2 3 14 15 8 9 10 11
13+3-same 4 5 12 6 7 0 1 2 3 14 15 8 9 10 11 13
13+3-mix 4 5 6 12 13 14 7 0 1 2 3 15 8 9 10 11
12+4-same 4 5 12 13 6 7 0 1 2 3 14 15 8 9 10 11
12+4-mix 4 5 6 7 12 13 14 15 0 1 2 3 8 9 10 11
10+6 4 5 6 12 13 14 7 0 1 2 3 15 8 9 10 11
MAP
mapfile -t layouts < "$out/layouts.txt"
"$b/erx_pipeline" "$b/d20.bin" "$out/ref" single > "$out/serial.csv"
for round in {0..6}; do
    dir="$out/run-$round"
    mkdir "$dir"
    for j in "${!layouts[@]}"; do
        read -r name cpus <<< "${layouts[(j+round*7)%15]}"
        team=${name%%-*}
        export OMP_PLACES="{${cpus// /\},\{}}"
        exe=erx_smt
        if [[ $name == *-base ]]; then exe=erx_fused; fi
        echo "$round $name $OMP_PLACES" | tee -a "$out/order.txt"
        "$b/$exe" "$b/d20.bin" "$dir/$name" "$team" > "$dir/$name.csv"
        if [[ $exe == erx_smt ]]; then
            actual=$(awk -F, 'NR>1 {if ($3!=1) exit 1; print $2}' "$dir/$name/$team/placement.csv" | paste -sd ' ')
            [[ $cpus == "$actual" ]] || { echo "Unexpected placement $actual" >&2; exit 1; }
        fi
    done
done
"${PYTHON:-.venv/bin/python}" python/test_speed/summarize_erx_smt.py "$out"
