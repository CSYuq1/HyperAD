#!/usr/bin/env bash
# 只回放已构建的程序。按三种顺序、独立进程对照八组线程配置和两种统计位置。
set -euo pipefail
cd "$(dirname "$0")/../.."
b=${1:-build/erx-trials}
out=${2:-results/erx/$(date +%Y-%m-%d_%H-%M-%S)_Beach_hybrid}
export OMP_PROC_BIND=close OMP_PLACES=${OMP_PLACES:-cores}
mkdir -p "$(dirname "$out")"
mkdir "$out"
echo "Results in $(realpath "$out")"
for pass in forward reverse rotated; do
    modes=(ordered local)
    case "$pass" in
        forward) teams=(1+1 2+1 4+1 1+2 1+4 2+2 2+4 4+4) ;;
        reverse) teams=(4+4 2+4 2+2 1+4 1+2 4+1 2+1 1+1); modes=(local ordered) ;;
        rotated) teams=(2+4 4+4 2+2 1+1 4+1 2+1 1+4 1+2) ;;
    esac
    if [[ $pass != reverse ]]; then
        ref="$out/ref"
        if [[ $pass == rotated ]]; then ref="$out/rotated-ref"; fi
        mkdir "$ref"
        for mode in single pipeline; do
            "$b/erx_pipeline" "$b/d20.bin" "$ref" "$mode" > "$ref/$mode-rate.csv"
        done
        cmp "$ref/single.bin" "$ref/pipeline.bin"
        cmp "$out/ref/single.bin" "$ref/single.bin"
    fi
    mkdir "$out/$pass"
    for t in "${teams[@]}"; do
        for mode in "${modes[@]}"; do
            name=${mode}_$t
            "$b/erx_hybrid" "$b/d20.bin" "$out/$pass" "$name" > "$out/$pass/$name.csv"
            if [[ $pass != forward ]]; then
                cmp "$out/forward/$name/scores.bin" "$out/$pass/$name/scores.bin"
            fi
        done
    done
done
