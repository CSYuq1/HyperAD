#!/usr/bin/env bash
# 按数据清单运行 C++ 转换器和吞吐量程序，输出逐轮和汇总 CSV。
set -euo pipefail
export LC_ALL=C

die() {
    printf '%s\n' "$*" >&2
    exit 1
}

repo=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
cd "$repo"
build_dir="$repo/build/erx-perf"
manifest="$repo/scripts/benchmarks/erx_datasets.tsv"
dimension_list=5,10,20,30,40,60,80,full
repeats=5
limit=
cpu=
buffer=99

while (( $# )); do
    case "$1" in
        --help)
            printf '%s\n' "Usage: bash $0 [--build-dir DIR] [--manifest TSV] [--dimensions 5,20,full] [--repeats N] [--lines N] [--cpu N]"
            exit
            ;;
        --build-dir|--manifest|--dimensions|--repeats|--lines|--cpu)
            (( $# >= 2 )) || die "缺少 $1 的值"
            case "$1" in
                --build-dir) build_dir=$2 ;;
                --manifest) manifest=$2 ;;
                --dimensions) dimension_list=$2 ;;
                --repeats) repeats=$2 ;;
                --lines) limit=$2 ;;
                --cpu) cpu=$2 ;;
            esac
            shift 2
            ;;
        *) die "未知参数 $1" ;;
    esac
done

[[ $repeats =~ ^[1-9][0-9]*$ ]] || die "--repeats 必须是正整数"
if [[ -n $limit ]]; then
    [[ $limit =~ ^[1-9][0-9]*$ ]] && (( limit >= buffer )) ||
        die "--lines 至少需要 $buffer 行"
fi
[[ -f "$build_dir/CMakeCache.txt" ]] ||
    die "找不到已配置的 CMake 构建目录 $build_dir，请设置 --build-dir"
build_dir=$(cd -- "$build_dir" && pwd -P)
[[ -r $manifest ]] || die "无法读取数据清单 $manifest"

declare -A seen_datasets=()
datasets=()
inputs=()
while IFS=$'\t' read -r dataset source || [[ -n $dataset ]]; do
    [[ -z $dataset || $dataset == \#* ]] && continue
    [[ $dataset =~ ^[A-Za-z0-9._-]+$ && -n $source && $source != *$'\t'* ]] ||
        die "数据清单格式应为 名称<TAB>路径，发现无效条目 $dataset"
    [[ ! -v "seen_datasets[$dataset]" ]] || die "数据清单中的名称重复 $dataset"
    [[ -r $source && -f $source ]] || die "找不到场景 $dataset 的输入 $source"
    case "${source,,}" in
        *.npy) ;;
        *.hdr) [[ -f ${source%.*} && -r ${source%.*} ]] ||
            die "找不到场景 $dataset 的 ENVI 辐亮度文件 ${source%.*}" ;;
        *) die "场景 $dataset 的输入应为 .npy 或 .hdr" ;;
    esac
    seen_datasets[$dataset]=1
    datasets+=("$dataset")
    inputs+=("$source")
done < "$manifest"
(( ${#datasets[@]} > 0 )) || die "数据清单为空 $manifest"

[[ $dimension_list =~ ^(5|10|20|30|40|60|80|full)(,(5|10|20|30|40|60|80|full))*$ ]] ||
    die "--dimensions 可选 5,10,20,30,40,60,80,full"
IFS=, read -ra dimensions <<< "$dimension_list"
declare -A seen_dimensions=()
targets=()
for dim in "${dimensions[@]}"; do
    [[ ! -v "seen_dimensions[$dim]" ]] || die "重复的投影维数 $dim"
    seen_dimensions[$dim]=1
    label=d$dim
    [[ $dim != full ]] || label=full
    targets+=("erx_eigen_${label}_lto_on_native_on")
done

if [[ -z $cpu ]]; then
    affinity=$(taskset -pc "$$")
    [[ $affinity =~ :[[:space:]]*([0-9]+) ]] || die "无法确定当前进程可用的 CPU"
    cpu=${BASH_REMATCH[1]}
fi
[[ $cpu =~ ^[0-9]+$ ]] || die "--cpu 必须是非负整数"
taskset -c "$cpu" true || die "当前进程无法使用 CPU $cpu"

build_type=$(sed -n 's/^CMAKE_BUILD_TYPE:[^=]*=//p' "$build_dir/CMakeCache.txt")
printf '构建目录 %s（%s），测速绑定 CPU %s\n' "$build_dir" "$build_type" "$cpu"
cmake --build "$build_dir" --target erx_convert_scan "${targets[@]}" --parallel 4

mkdir -p "$repo/results/erx"
result_dir=$(mktemp -d "$repo/results/erx/batch_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
work=$(mktemp -d "$build_dir/erx-batch.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf '结果目录 %s\n' "$result_dir"

runs="$result_dir/runs.csv"
printf 'dataset,dimension,round,raw_bands,pixels_per_line,scored_lines,scored_spectra,elapsed_ns,lines_per_s,spectra_per_s,mean_us_per_line\n' > "$runs"
printf 'build_dir=%s\nbuild_type=%s\nbackend=eigen\nlto=on\nnative=on\ncpu=%s\ndimensions=%s\nrepeats=%s\nbuffer=%s\nseed=23\nline_limit=%s\n' \
    "$build_dir" "$build_type" "$cpu" "$dimension_list" "$repeats" "$buffer" "$limit" > "$result_dir/settings.txt"
cp -- "$manifest" "$result_dir/datasets.tsv"

scan="$work/scan.bin"
scores="$work/scores.bin"
convert_options=(--normalise --buffer "$buffer")
[[ -z $limit ]] || convert_options+=(--lines "$limit")

for dataset_index in "${!datasets[@]}"; do
    dataset=${datasets[dataset_index]}
    source=${inputs[dataset_index]}
    for dim_index in "${!dimensions[@]}"; do
        dim=${dimensions[dim_index]}
        projection=$dim
        [[ $dim != full ]] || projection=0
        target=${targets[dim_index]}
        printf '\n[%s] 维数 %s，正在转换 %s\n' "$dataset" "$dim" "$source"
        rm -f -- "$scan"
        "$build_dir/erx_convert_scan" "$source" "$scan" --dims "$projection" "${convert_options[@]}"
        IFS=' ' read -r lines pixels bands _ < "$scan"
        scored=$((lines - buffer + 1))
        for ((round = 1; round <= repeats; ++round)); do
            ns=$(taskset -c "$cpu" "$build_dir/throughput/$target" "$scan" "$scores")
            [[ $ns =~ ^[1-9][0-9]*$ ]] || die "$target 返回了无效的耗时 $ns"
            awk -v ds="$dataset" -v dim="$dim" -v run="$round" -v reps="$repeats" \
                -v bands="$bands" -v pixels="$pixels" -v n="$scored" -v ns="$ns" 'BEGIN {
                    lines = n*1e9/ns
                    spectra = lines*pixels
                    us_per_line = ns/n/1000
                    printf "%s,%s,%d,%d,%d,%d,%.0f,%s,%.3f,%.3f,%.3f\n",
                        ds, dim, run, bands, pixels, n, n*pixels, ns, lines, spectra, us_per_line
                    printf "  %d/%d  %.2f us/行  %.0f 行/秒  %.0f 光谱/秒\n",
                        run, reps, us_per_line, lines, spectra > "/dev/stderr"
                }' >> "$runs"
        done
    done
done

# 同一维数按轮累加场景的耗时、行数和光谱数，再取各轮中位数。
awk -F, -v repeats="$repeats" '
function collect(scope, dataset, dim, round, bands, pixels, lines, spectra, ns,    key) {
    key = scope SUBSEP dataset SUBSEP dim
    if (!(key in record)) {
        record[key] = scope "," dataset "," dim "," bands "," pixels
        order[++groups] = key
    }
    line_count[key,round] += lines
    spectrum_count[key,round] += spectra
    elapsed[key,round] += ns
}
function median(values, size,    i,j,value) {
    for (i=2; i<=size; ++i) {
        value=values[i]
        for (j=i-1; j>=1 && values[j]>value; --j) values[j+1]=values[j]
        values[j+1]=value
    }
    return size%2 ? values[(size+1)/2] : (values[size/2]+values[size/2+1])/2
}
NR == 1 { next }
{
    collect("dataset",$1,$2,$3,$4,$5,$6,$7,$8)
    collect("all","",$2,$3,"","",$6,$7,$8)
}
END {
    print "scope,dataset,dimension,raw_bands,pixels_per_line,repeats,scored_lines_per_round,scored_spectra_per_round,median_seconds,median_lines_per_s,median_spectra_per_s,median_us_per_line"
    for (group=1; group<=groups; ++group) {
        key=order[group]
        for (run=1; run<=repeats; ++run) {
            seconds[run]=elapsed[key,run]/1e9
            lines_per_s[run]=line_count[key,run]/seconds[run]
            spectra_per_s[run]=spectrum_count[key,run]/seconds[run]
            us_per_line[run]=elapsed[key,run]/line_count[key,run]/1000
        }
        printf "%s,%d,%.0f,%.0f,%.9f,%.3f,%.3f,%.3f\n", record[key], repeats, line_count[key,1],
            spectrum_count[key,1], median(seconds,repeats), median(lines_per_s,repeats),
            median(spectra_per_s,repeats), median(us_per_line,repeats)
    }
}' "$runs" > "$result_dir/summary.csv"

printf '\n批量测速完成\n逐轮结果 %s\n汇总结果 %s\n' "$runs" "$result_dir/summary.csv"
