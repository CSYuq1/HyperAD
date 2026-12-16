#!/usr/bin/env bash
# 使用 strace 统计系统调用延迟，分别汇总检测窗口内外的调用。
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/../.."
# 可直接修改默认值。命令行参数优先，ERX Run 会传入场景、行数和次数。
build=build/erx-perf  # --build-dir：已配置的构建目录
dataset=all          # --dataset：Beach、Synthetic、SNP、AVIRIS-NG 或 all
dims=5,20            # --dimensions：逗号分隔，从 5,10,20,30,40,60,80,full 中选
repeats=3            # --repeats：每组回放次数，填正整数
lines=               # --lines：至少 99 行，含 98 行预热。留空或填 full 测完整场景
# --cpu 可指定允许使用的逻辑 CPU 编号，默认取当前进程可用的第一个。
cpu=$(taskset -pc "$$" | sed -E 's/.*: ([0-9]+).*/\1/')
die() { echo "$*" >&2; exit 1; }
# 解析参数。full 不向转换器传行数限制。
while (($#)); do
    case $1 in
        -h|--help) echo "Usage: $0 [--dataset NAME|all] [--dimensions 5,20,full] [--repeats N] [--lines N|full] [--cpu N] [--build-dir DIR]"; exit ;;
        --dataset) dataset=${2:?} ;;
        --dimensions) dims=${2:?} ;;
        --repeats) repeats=${2:?} ;;
        --lines) lines=${2:?} ;;
        --cpu) cpu=${2:?} ;;
        --build-dir) build=${2:?} ;;
        *) die "Unknown option: $1" ;;
    esac
    shift 2
done
[[ $repeats =~ ^[1-9][0-9]*$ && $cpu =~ ^[0-9]+$ ]] || die "Invalid repeats or CPU"
[[ $dims =~ ^(5|10|20|30|40|60|80|full)(,(5|10|20|30|40|60|80|full))*$ ]] || die "Invalid dimensions"
options=(--normalise --buffer 99)
[[ $lines != full ]] || lines=
if [[ $lines ]]; then
    [[ $lines =~ ^[1-9][0-9]*$ && $lines -ge 99 ]] || die "Need at least 99 lines"
    options+=(--lines "$lines")
fi
taskset -c "$cpu" true
# 优先使用系统 strace，找不到时使用项目构建目录中的本地版本。
tracer=$(command -v strace || echo build/tools/strace)
[[ -x $tracer ]] || die "Install strace (Fedora: sudo dnf install strace)"
command -v gawk >/dev/null || die "Install gawk"
"$tracer" --syscall-times=ns -o /dev/null true || die "Cannot trace child processes"
IFS=, read -ra dimensions <<< "$dims"
# 每个维度对应一个独立编译的 Eigen 可执行程序。
declare -A targets
for dim in "${dimensions[@]}"; do
    [[ ! -v targets[$dim] ]] || die "Duplicate dimension: $dim"
    label=d$dim
    [[ $dim != full ]] || label=full
    targets[$dim]=erx_eigen_${label}_lto_on_native_on
done
manifest=scripts/benchmarks/erx_datasets.tsv
awk -F '\t' -v name="$dataset" '!/^#/ && ($1==name || name=="all"){found=1} END{exit !found}' "$manifest" || die "Unknown dataset"
[[ -x $build/erx_convert_scan ]] || die "Run: cmake --build $build --target erx_convert_scan"
for target in "${targets[@]}"; do
    [[ -x $build/throughput/$target ]] || die "Run: cmake --build $build --target erx_throughput_all"
done
out="results/erx/$(TZ=Asia/Shanghai date +%F_%H-%M-%S)_${dataset}_syscall-latency"
mkdir -p results/erx
mkdir "$out"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
echo "Results: $PWD/$out"
printf 'cpu=%s\ndimensions=%s\nrepeats=%s\nlines=%s\nbuild=%s\n' "$cpu" "$dims" "$repeats" "${lines:-full}" "$build" > "$out/settings.txt"
"$tracer" -V >> "$out/settings.txt"
echo 'dataset,dimension,phase,syscall,count,errors,total_us,mean_us,p50_us,p95_us,p99_us,max_us' > "$out/summary.partial.csv"
# 逐个场景转换、回放并解析日志。全部成功后才将临时汇总改为正式文件。
while IFS=$'\t' read -r name source; do
    [[ $name && $name != \#* ]] || continue
    [[ $dataset == all || $dataset == "$name" ]] || continue
    [[ $name =~ ^[A-Za-z0-9_-]+$ ]] || die "Invalid dataset name"
    for dim in "${dimensions[@]}"; do
        dir="$out/$name/$dim"
        mkdir -p "$dir"
        projection=$dim
        [[ $dim != full ]] || projection=0
        rm -f -- "$work/scan.bin"
        "$build/erx_convert_scan" "$source" "$work/scan.bin" --dims "$projection" "${options[@]}"
        taskset -c "$cpu" "$tracer" --syscall-times=ns -s 20 -o "$dir/trace.log" \
            "$build/throughput/${targets[$dim]}" "$work/scan.bin" "$work/scores.bin" \
            --repeat "$repeats" --trace-markers > /dev/null 2>"$dir/replay.log" ||
            die "Trace failed: $dir/replay.log"
        gawk -v scene="$name" -v dim="$dim" -v repeats="$repeats" -v calls="$dir/calls.csv" \
            -f scripts/benchmarks/erx_syscall_latency.awk "$dir/trace.log" >> "$out/summary.partial.csv"
    done
done < "$manifest"
mv "$out/summary.partial.csv" "$out/summary.csv"
echo "Completed: $PWD/$out/summary.csv"
