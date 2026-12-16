#!/usr/bin/env bash
# 批量测吞吐量，可在正式计时结束后另跑一轮 perf。日常使用请打开 erx_run.sh。
set -euo pipefail
export LC_ALL=C

die() {
    printf '%s\n' "$*" >&2
    exit 1
}

repo=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
cd "$repo"
# 可直接修改默认值。命令行参数优先，ERX Run 会传入场景、行数和次数。
build_dir="$repo/build/erx-perf"                 # --build-dir：已配置的构建目录
manifest="$repo/scripts/benchmarks/erx_datasets.tsv" # --manifest：场景名和路径的 TSV 清单
backend=eigen                                   # --backend：eigen、aot 或 aot_pixel
selected_dataset=all                             # --dataset：清单中的场景名或 all
dimension_list=5,10,20,30,40,60,80,full          # --dimensions：从这些维度中选，用逗号分隔
repeats=5                                       # --repeats：每组回放次数，填正整数
limit=                                          # --lines：至少 99 行。留空或填 full 测完整场景
cpu=                                            # --cpu：逻辑 CPU 编号，留空则自动选
buffer=99                                       # 第 99 行起产生分数，前 98 行预热

# perf 采样在正式吞吐量计时结束后单独执行。
hotspots=false
profile=false       # true 或传 --perf 开启采样
perf_build_dir=     # --perf-build-dir：帧指针构建目录，填入即开启 perf。留空使用 DWARF
perf_seconds=3      # --perf-seconds：目标采样时长，单位秒，填入即开启 perf
perf_frequency=997  # 采样频率，单位 Hz

while (( $# )); do
    case "$1" in
        --help)
            printf '%s\n' "Usage: bash $0 [--build-dir DIR] [--backend eigen|aot|aot_pixel] [--manifest TSV] [--dataset NAME|all] [--dimensions 5,20,full] [--repeats N] [--lines N] [--cpu N]" \
                "       [--perf | --hotspots] [--perf-build-dir DIR] [--perf-seconds SECONDS] [--perf-frequency HZ]"
            exit
            ;;
        --hotspots)
            hotspots=true
            profile=true
            shift
            ;;
        --perf)
            profile=true
            shift
            ;;
        --backend|--build-dir|--manifest|--dataset|--dimensions|--repeats|--lines|--cpu|--perf-build-dir|--perf-seconds|--perf-frequency)
            (( $# >= 2 )) || die "Missing value for $1"
            case "$1" in
                --backend) backend=$2 ;;
                --build-dir) build_dir=$2 ;;
                --manifest) manifest=$2 ;;
                --dataset) selected_dataset=$2 ;;
                --dimensions) dimension_list=$2 ;;
                --repeats) repeats=$2 ;;
                --lines) limit=$2 ;;
                --cpu) cpu=$2 ;;
                --perf-build-dir) profile=true; perf_build_dir=$2 ;;
                --perf-frequency) profile=true; perf_frequency=$2 ;;
                --perf-seconds) profile=true; perf_seconds=$2 ;;
            esac
            shift 2
            ;;
        *) die "Unknown option $1" ;;
    esac
done

case "$backend" in
    eigen) ;;
    aot|aot_pixel)
        [[ $dimension_list == 20 && $selected_dataset == Beach ]] || die "AOT requires --dataset Beach --dimensions 20" ;;
    *) die "Unknown backend $backend" ;;
esac
[[ $repeats =~ ^[1-9][0-9]*$ ]] || die "--repeats must be a positive integer"
[[ $limit != full ]] || limit=
if [[ -n $limit ]]; then
    [[ $limit =~ ^[1-9][0-9]*$ ]] && (( limit >= buffer )) ||
        die "--lines must be at least $buffer"
fi
[[ -f "$build_dir/CMakeCache.txt" ]] ||
    die "Missing CMake build directory $build_dir. Set --build-dir to a configured build."
build_dir=$(cd -- "$build_dir" && pwd -P)
[[ -r $manifest ]] || die "Cannot read dataset manifest $manifest"

if $profile; then
    [[ $perf_seconds =~ ^[0-9]+([.][0-9]+)?$ ]] &&
        awk -v seconds="$perf_seconds" 'BEGIN { exit !(seconds > 0) }' ||
        die "--perf-seconds must be greater than zero"
    [[ $perf_frequency =~ ^[1-9][0-9]*$ ]] || die "Invalid --perf-frequency"
    command -v perf >/dev/null || die "Cannot find perf"
    collapse_script="$(perf --exec-path)/scripts/python/stackcollapse.py"
    [[ -r $collapse_script ]] || die "Cannot find perf stack export script $collapse_script"
    if [[ -n $perf_build_dir ]]; then
        [[ -f "$perf_build_dir/CMakeCache.txt" ]] ||
            die "Missing CMake build directory for frame-pointer profiling: $perf_build_dir"
        perf_build_dir=$(cd -- "$perf_build_dir" && pwd -P)
        call_graph=fp
    else
        perf_build_dir=$build_dir
        call_graph=dwarf,32768
    fi
fi

# 先筛选所需场景，再检查源文件，单场景测试无需下载其他数据集。
declare -A seen_datasets=()
datasets=()
inputs=()
while IFS=$'\t' read -r dataset source || [[ -n $dataset ]]; do
    [[ -z $dataset || $dataset == \#* ]] && continue
    [[ $selected_dataset == all || $dataset == "$selected_dataset" ]] || continue
    [[ $dataset =~ ^[A-Za-z0-9._-]+$ && $dataset != . && $dataset != .. &&
        -n $source && $source != *$'\t'* ]] ||
        die "Invalid manifest entry $dataset. Expected name<TAB>path."
    [[ ! -v "seen_datasets[$dataset]" ]] || die "Duplicate dataset name $dataset"
    [[ -r $source && -f $source ]] || die "Cannot read input for $dataset: $source"
    case "${source,,}" in
        *.npy) ;;
        *.hdr) [[ -f ${source%.*} && -r ${source%.*} ]] ||
            die "Cannot read ENVI radiance for $dataset: ${source%.*}" ;;
        *) die "Input for $dataset must be an .npy or .hdr file" ;;
    esac
    seen_datasets[$dataset]=1
    datasets+=("$dataset")
    inputs+=("$source")
done < "$manifest"
(( ${#datasets[@]} > 0 )) || die "No dataset $selected_dataset in $manifest"

[[ $dimension_list =~ ^(5|10|20|30|40|60|80|full)(,(5|10|20|30|40|60|80|full))*$ ]] ||
    die "--dimensions accepts 5,10,20,30,40,60,80,full"
IFS=, read -ra dimensions <<< "$dimension_list"
# 将维度映射为 CMake 目标。full 表示直接使用全部原始波段。
declare -A seen_dimensions=()
targets=()
for dim in "${dimensions[@]}"; do
    [[ ! -v "seen_dimensions[$dim]" ]] || die "Duplicate projection dimension $dim"
    seen_dimensions[$dim]=1
    label=d$dim
    [[ $dim != full ]] || label=full
    targets+=("erx_${backend}_${label}_lto_on_native_on")
done

# 把不同回放绑定到同一逻辑 CPU，降低跨核调度造成的波动。
if [[ -z $cpu ]]; then
    affinity=$(taskset -pc "$$")
    [[ $affinity =~ :[[:space:]]*([0-9]+) ]] || die "Cannot determine an available logical CPU"
    cpu=${BASH_REMATCH[1]}
fi
[[ $cpu =~ ^[0-9]+$ ]] || die "--cpu must be a nonnegative integer"
taskset -c "$cpu" true || die "CPU $cpu is outside the current affinity mask"

build_type=$(sed -n 's/^CMAKE_BUILD_TYPE:[^=]*=//p' "$build_dir/CMakeCache.txt")
printf 'Build %s (%s), CPU %s\n' "$build_dir" "$build_type" "$cpu"
# 计时与采样只使用已构建的程序，防止分析过程中覆盖旧记录依赖的 ELF。
[[ -x $build_dir/erx_convert_scan ]] || die "Run: cmake --build $build_dir --target erx_convert_scan"
builds=("$build_dir")
if $profile && [[ $perf_build_dir != "$build_dir" ]]; then builds+=("$perf_build_dir"); fi
for dir in "${builds[@]}"; do
    if $hotspots; then
        grep -Eq '^CMAKE_BUILD_TYPE:[^=]*=(Release|RelWithDebInfo)$' "$dir/CMakeCache.txt" ||
            die "Use a Release or RelWithDebInfo build for hotspot analysis: $dir"
    fi
    for target in "${targets[@]}"; do
        [[ -x $dir/throughput/$target ]] || die "Run: cmake --build $dir --target $target"
    done
done

mkdir -p "$repo/results/erx"
started_at=$(TZ=Asia/Shanghai date '+%FT%T%:z')
stamp=${started_at:0:19}
stamp=${stamp/T/_}
stamp=${stamp//:/-}
scene_label="${#datasets[@]}-scenes"
if (( ${#datasets[@]} == 1 )); then scene_label=${datasets[0]}; fi
dimension_label="${#dimensions[@]}-dims"
if (( ${#dimensions[@]} == 1 )); then
    dimension_label="d${dimensions[0]}"
    [[ ${dimensions[0]} != full ]] || dimension_label=all-bands
fi
scan_label=full-scene
[[ -z $limit ]] || scan_label="first-${limit}-lines"
repeat_label="${repeats}-runs"
if (( repeats == 1 )); then repeat_label=1-run; fi
measurement=throughput
if $profile; then measurement=throughput-perf; fi
if [[ $backend != eigen ]]; then measurement="${backend}_$measurement"; fi
# 每批结果独立保存，临时扫描文件在退出时自动清理。
base_dir="$repo/results/erx/${stamp}_${scene_label}_${dimension_label}_${scan_label}_${repeat_label}_${measurement}"
result_dir=$base_dir
suffix=2
while ! mkdir -- "$result_dir" 2>/dev/null; do
    [[ -e $result_dir || -L $result_dir ]] || die "Cannot create results directory $result_dir"
    result_dir="${base_dir}_${suffix}"
    (( suffix += 1 ))
done
work=$(mktemp -d "$build_dir/erx-batch.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'Results directory: %s\n' "$result_dir"

runs="$result_dir/runs.csv"
printf 'dataset,dimension,round,raw_bands,pixels_per_line,scored_lines,scored_spectra,elapsed_ns,lines_per_s,spectra_per_s,mean_us_per_line\n' > "$runs"
printf 'started_at=%s\nbuild_dir=%s\nbuild_type=%s\nbackend=%s\nlto=on\nnative=on\ncpu=%s\ndimensions=%s\nrepeats=%s\nbuffer=%s\nseed=23\nline_limit=%s\n' \
    "$started_at" "$build_dir" "$build_type" "$backend" "$cpu" "$dimension_list" "$repeats" "$buffer" "$limit" > "$result_dir/settings.txt"
# 结果目录仅记录真正参与本次实验的数据集。
for i in "${!datasets[@]}"; do
    printf "%s\t%s\n" "${datasets[i]}" "${inputs[i]}"
done > "$result_dir/datasets.tsv"

profile_failures=0
if $profile; then
    mkfifo "$work/control" "$work/ack"
    profiles="$result_dir/profiles.csv"
    printf 'dataset,dimension,replays,scored_lines,scored_spectra,scoring_seconds,samples,samples_with_erx_entry,lost_samples,recording\n' > "$profiles"
    printf 'perf_build_dir=%s\nperf_event=cpu-clock:u\nperf_frequency=%s\nperf_call_graph=%s\nperf_target_seconds=%s\n' \
        "$perf_build_dir" "$perf_frequency" "$call_graph" "$perf_seconds" >> "$result_dir/settings.txt"
fi

# 同一份输入另跑 perf，利用 FIFO 控制采样窗口，排除读取和预热。
record_profile() {
    local dataset=$1 dim=$2 target=$3 scored=$4 pixels=$5 fastest_ns=$6
    local directory="$result_dir/profiles/$dataset/$dim"
    local perf_repeats ns sample_counts samples entry_samples lost stats log
    mkdir -p "$directory" || return 1
    local binary="$perf_build_dir/throughput/$target"
    if $hotspots; then
        cp -- "$binary" "$directory/$target" || return 1
        binary="$directory/$target"
    fi
    log="$directory/record.log"
    perf_repeats=$(awk -v seconds="$perf_seconds" -v ns="$fastest_ns" \
        'BEGIN { count=seconds*1e9/ns; printf "%.0f\n", (count>int(count) ? int(count)+1 : int(count)) }' \
        2>"$log") || return 1
    (( perf_repeats > 0 )) || perf_repeats=1
    printf '  Recording perf over %s replays\n' "$perf_repeats"

    ns=$(perf record --no-buildid-cache -m 256 -e cpu-clock:u -F "$perf_frequency" \
        --call-graph "$call_graph" --delay=-1 --control="fifo:$work/control,$work/ack" \
        -o "$directory/score.perf.data" -- taskset -c "$cpu" "$binary" "$scan" "$scores" \
        --repeat "$perf_repeats" --perf-control "$work/control" "$work/ack" 2>>"$log") || return 1
    [[ $ns =~ ^[1-9][0-9]*$ ]] || return 1
    perf script -i "$directory/score.perf.data" -s "$collapse_script" \
        > "$directory/score.collapsed" 2>>"$log" || return 1
    sample_counts=$(awk '{count += $NF; if ($0 ~ /;erx_throughput/) entry += $NF}
                         END {print count+0, entry+0}' "$directory/score.collapsed") || return 1
    read -r samples entry_samples <<< "$sample_counts"
    if (( samples == 0 )); then
        printf 'No samples recorded\n' >> "$log"
        return 1
    fi
    stats=$(perf report --stats -i "$directory/score.perf.data" 2>>"$log") || return 1
    lost=$(awk '/cpu-clock:u stats:/ {event=1} event && /LOST_SAMPLES events:/ {count += $NF}
                END {print count+0}' <<< "$stats") || return 1
    awk -v ds="$dataset" -v dim="$dim" -v passes="$perf_repeats" -v n="$scored" -v pixels="$pixels" \
        -v ns="$ns" -v samples="$samples" -v entry="$entry_samples" -v lost="$lost" 'BEGIN {
            printf "%s,%s,%d,%.0f,%.0f,%.9f,%d,%d,%d,profiles/%s/%s/score.collapsed\n",
                ds, dim, passes, passes*n, passes*n*pixels, ns/1e9, samples, entry, lost, ds, dim
        }' >> "$profiles" || return 1
    printf '  perf: %s samples, %s with an ERX entry frame, %s lost\n' "$samples" "$entry_samples" "$lost"
}

scan="$work/scan.bin"
scores="$work/scores.bin"
convert_options=(--normalise --buffer "$buffer")
[[ -z $limit ]] || convert_options+=(--lines "$limit")

# 逐场景、逐维度转换并回放。每次仅保留一个临时扫描文件。
for dataset_index in "${!datasets[@]}"; do
    dataset=${datasets[dataset_index]}
    source=${inputs[dataset_index]}
    for dim_index in "${!dimensions[@]}"; do
        dim=${dimensions[dim_index]}
        projection=$dim
        [[ $dim != full ]] || projection=0
        target=${targets[dim_index]}
        printf '\n[%s] Dimension %s: converting %s\n' "$dataset" "$dim" "$source"
        rm -f -- "$scan"
        "$build_dir/erx_convert_scan" "$source" "$scan" --dims "$projection" "${convert_options[@]}"
        IFS=' ' read -r lines pixels bands _ < "$scan"
        scored=$((lines - buffer + 1))
        fastest_ns=0
        for ((round = 1; round <= repeats; ++round)); do
            ns=$(taskset -c "$cpu" "$build_dir/throughput/$target" "$scan" "$scores")
            [[ $ns =~ ^[1-9][0-9]*$ ]] || die "$target returned an invalid duration: $ns"
            if (( fastest_ns == 0 || ns < fastest_ns )); then fastest_ns=$ns; fi
            awk -v ds="$dataset" -v dim="$dim" -v run="$round" -v reps="$repeats" \
                -v bands="$bands" -v pixels="$pixels" -v n="$scored" -v ns="$ns" 'BEGIN {
                    lines = n*1e9/ns
                    spectra = lines*pixels
                    us_per_line = ns/n/1000
                    printf "%s,%s,%d,%d,%d,%d,%.0f,%s,%.3f,%.3f,%.3f\n",
                        ds, dim, run, bands, pixels, n, n*pixels, ns, lines, spectra, us_per_line
                    printf "  %d/%d  %.2f us/line  %.0f lines/s  %.0f spectra/s\n",
                        run, reps, us_per_line, lines, spectra > "/dev/stderr"
                }' >> "$runs"
        done
        if $profile && ! record_profile "$dataset" "$dim" "$target" "$scored" "$pixels" "$fastest_ns"; then
            printf '  perf failed; see %s/profiles/%s/%s/record.log\n' "$result_dir" "$dataset" "$dim" >&2
            profile_failures=$((profile_failures + 1))
        elif $hotspots; then
            bash scripts/benchmarks/erx_hotspots.sh "$result_dir/profiles/$dataset/$dim/score.perf.data"
        fi
    done
done

# 先按轮次汇总每个维度的总工作量和总耗时，再取多轮中位数。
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

printf '\nBenchmark complete\nRuns: %s\nSummary: %s\n' "$runs" "$result_dir/summary.csv"
if $profile; then
    printf 'Profiles: %s\n' "$profiles"
    (( profile_failures == 0 )) || die "$profile_failures perf recordings failed"
fi
