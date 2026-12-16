#!/usr/bin/env bash
# 对单份 ERX perf 记录按指令采样数排序，保留热点附近的汇编和内联源码位置。
set -euo pipefail
export LC_ALL=C
data=${1:?Usage: erx_hotspots.sh /path/to/score.perf.data}
dir=$(dirname -- "$data")
# 老记录指向构建树，必须拒绝已被另一次编译覆盖的程序。
read -r recorded binary < <(perf buildid-list -i "$data" | awk '/\/erx_(eigen|aot|aot_pixel)_.*_lto_on_native_on$/ {print; exit}') ||
    { echo "No ERX throughput Build ID in $data" >&2; exit 1; }
actual=$(readelf -n "$binary" | awk '/Build ID:/ {print $3}')
[[ $actual == "$recorded" ]] || { echo "Build ID mismatch: $binary" >&2; exit 1; }

perf report --stdio --no-children --no-inline -g none -i "$data" > "$dir/functions.txt"
# -n 输出原始命中数，避免把每个函数内部的百分比混在一起排名。
perf annotate --stdio -n -M intel --dsos "${binary##*/}" -i "$data" > "$dir/annotated.asm"
awk '$1 ~ /^[0-9]+$/ && $1 > 0 && $2 == ":" && $3 ~ /^[0-9a-f]+:$/ {
    sub(/ <.*/, "")
    hits=$1; $1=NR; $2=""
    print hits, $0
}' "$dir/annotated.asm" | sort -k1,1nr -k2,2n | sed -n '1,20p' > "$dir/top.txt"
[[ -s $dir/top.txt ]] || { echo "No sampled instructions in $data" >&2; exit 1; }

{
    read -r _ first _ < "$dir/top.txt"
    echo "Samples | annotated.asm line | address | Intel assembly"
    while read -r hits line address instruction; do
        printf '\n%s | %s | %s | %s\n' "$hits" "$line" "${address%:}" "$instruction"
        addr2line -e "$binary" -i "0x${address%:}" | sed "s|^$PWD/||"
        if (( line == first )); then
            echo "  Surrounding instructions (samples on the left)"
            awk -v n="$line" 'NR >= n-16 && NR <= n+8 {
                sub(/ <.*/, ""); print (NR == n ? " ->" : "   "), $0
            }' "$dir/annotated.asm"
        fi
    done < "$dir/top.txt"
} > "$dir/hotspots.txt"
printf '  Hotspots: %s/hotspots.txt\n' "$dir"
sed -n '1,5p' "$dir/top.txt" | cut -c1-120
