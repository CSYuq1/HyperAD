#!/usr/bin/env bash
# Linux AMD Zen 4。性能计数与 IBS 采样分别运行，原程序仅作为额外的 IBS 对照。
set -euo pipefail
cd "$(dirname "$0")/../.."
b=${1:?build directory}
out=${2:?completed erx_prefetch directory}
export OMP_PROC_BIND=close OMP_PLACES=${OMP_PLACES:-cores} LC_ALL=C
root="$out/perf"
mkdir "$root"
head -1 "$b/d20.bin" > "$out/scan-header.txt"
cp "$b/erx_prefetch" "$b/erx_fused" "$root/"
for exe in erx_prefetch erx_fused; do
    nm -nSC "$root/$exe" > "$root/$exe.symbols"
done
events='l2_cache_req_stat.dc_access_in_l2:u,l2_cache_req_stat.dc_hit_in_l2:u,ls_dmnd_fills_from_sys.dram_io_near:u,l2_pf_miss_l2_l3.all:u'
for r in 0 1 2; do
    for team in 6+2 7+1; do
        read -r -a names < "$out/$team/selection.txt"
        for j in "${!names[@]}"; do
            name=${names[(j+3*r)%7]}
            dir="$root/$team/$name/$r"
            mkdir -p "$dir"
            ref="$out/$team/run-0/original/scores.bin"
            cmd=("$root/erx_prefetch" "$b/d20.bin" "$dir" "$team" "$name")
            echo "$team $name $r"
            if [[ $name != original ]]; then
                mkfifo "$dir/ctl" "$dir/ack"
                timeout 20 perf stat --control="fifo:$dir/ctl,$dir/ack" -D -1 -x, -o "$dir/stat.csv" \
                    -e "$events" -- "${cmd[@]}" stat > "$dir/stat.log"
                unlink "$dir/ctl"; unlink "$dir/ack"
                cmp "$ref" "$dir/scores.bin"
                cmd+=(ibs)
                scores="$dir/scores.bin"
            else
                cmd=("$root/erx_fused" "$b/d20.bin" "$dir" "$team")
                scores="$dir/$team/scores.bin"
            fi
            perf record -o "$dir/ibs.data" -d -W --sample-cpu -e ibs_op// -c 150007 -- \
                "${cmd[@]}" > "$dir/ibs.log" 2>&1
            cmp "$ref" "$scores"
        done
    done
done
"${PYTHON:-.venv/bin/python}" python/test_speed/erx_prefetch_perf.py "$out"
