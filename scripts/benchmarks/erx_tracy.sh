#!/usr/bin/env bash
# 回放 ERX，支持 Tracy 调用时间线和独立的延迟分位数统计。
set -euo pipefail
cd "$(dirname -- "$0")/../.."
# 可直接改下面的默认值。命令行传入对应选项时，以命令行为准。
dataset=all  # --dataset：Beach、Synthetic、SNP、AVIRIS-NG 或 all
lines=full      # --lines：至少 99 行，前 98 行用于预热。full 表示读取完整场景
repeats=1     # --repeats：每个场景的回放次数，填正整数
build=         # --build-dir：已配置的构建目录，例如 build/erx-tracy。留空则自动选

# --target 可选值
#   erx_eigen_tracy           固定维 Eigen
#   erx_eigen_runtime_tracy   动态维 Eigen
#   erx_manual_tracy          固定维手写 baseline
#   erx_manual_runtime_tracy  动态维手写 baseline
#   erx_percentiles          输出 P50、P95、P99，无需连接 Tracy
target=erx_eigen_tracy

# 投影维度取自所选构建目录的 CMake ERX_DIM，可选 5、10、20、30、40、60、80。
# _tracy 目标等待本机图形端连接 60 秒。dataset=all 时，每个场景需重新连接。
# RX 使用合成输入，可在 CLion 直接启动 rx_threshold_tracy。
# 示例：bash scripts/benchmarks/erx_tracy.sh --dataset AVIRIS-NG --target erx_percentiles
manifest=scripts/benchmarks/erx_datasets.tsv

die() { printf '%s\n' "$*" >&2; exit 1; }
# 读取可选参数，数据文件路径由清单自动查找。
while (($#)); do
    case $1 in
        -h|--help)
            echo "Usage: $0 [--dataset Beach|Synthetic|SNP|AVIRIS-NG|all] [--lines N|full] [--repeats N]"
            echo "       [--target erx_eigen_tracy|erx_eigen_runtime_tracy|erx_manual_tracy|erx_manual_runtime_tracy|erx_percentiles] [--build-dir DIR]"
            exit ;;
        --dataset) dataset=${2:?Missing dataset} ;;
        --target) target=${2:?Missing target} ;;
        --lines) lines=${2:?Missing line count} ;;
        --repeats) repeats=${2:?Missing repeat count} ;;
        --build-dir) build=${2:?Missing build directory} ;;
        *) die "Unknown option: $1 (see --help)" ;;
    esac
    shift 2
done
case $target in
    erx_eigen_tracy|erx_manual_tracy|erx_eigen_runtime_tracy|erx_manual_runtime_tracy|erx_percentiles) ;;
    *) die "Unknown target: $target" ;;
esac
[[ $repeats =~ ^[1-9][0-9]*$ ]] || die "Expected a positive repeat count"
options=(--buffer 99 --normalise)
if [[ $lines != full ]]; then
    [[ $lines =~ ^[1-9][0-9]*$ && $lines -ge 99 ]] || die "Use at least 99 lines or full"
    options+=(--lines "$lines")
fi
# 同时保存场景名和源文件路径，按清单顺序回放。
scenes=()
inputs=()
while IFS=$'\t' read -r name source; do
    [[ $name && $name != \#* ]] || continue
    [[ $dataset == all || $dataset == "$name" ]] || continue
    [[ $name =~ ^[A-Za-z0-9_-]+$ && -f $source && -r $source ]] || die "Invalid dataset entry: $name $source"
    scenes+=("$name")
    inputs+=("$source")
done < "$manifest"
((${#scenes[@]})) || die "Unknown dataset: $dataset (see $manifest)"

# 优先复用 CLion 的 Release 构建。读取已有投影维度，避免转换器和检测器维度不一致。
if [[ -z $build ]]; then
    for dir in cmake-build-llvm cmake-build-llvm_release build/erx-tracy cmake-build-release; do
        if grep -qs '^HYPERAD_ENABLE_TRACY:BOOL=ON$' "$dir/CMakeCache.txt"; then
            build=$dir
            break
        fi
    done
    if [[ -z $build ]]; then
        build=build/erx-tracy
        cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DHYPERAD_ENABLE_TRACY=ON
    fi
fi
cache="$build/CMakeCache.txt"
[[ -f $cache ]] || die "Missing CMake cache: $cache"
cmake_bin=$(sed -n 's/^CMAKE_COMMAND:INTERNAL=//p' "$cache")
[[ -x $cmake_bin ]] || cmake_bin=cmake
"$cmake_bin" --build "$build" --target erx_convert_scan "$target" --parallel 4
if ! dim=$(sed -n 's/^ERX_DIM:[^=]*=//p' "$cache") || [[ ! ${dim:-} =~ ^[1-9][0-9]*$ ]]; then
    die "Missing or invalid ERX_DIM in $cache"
fi
# 临时目录放转换后的大文件，结果目录只保存分数和统计。
work=$(mktemp -d "$build/erx-scan.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir -p results/erx
base="results/erx/$(TZ=Asia/Shanghai date +%F_%H-%M-%S)_${dataset}_d${dim}_${target}"
out=$base
i=0
while [[ -e $out ]]; do ((++i)); out="${base}_$i"; done
mkdir "$out"
echo "Results: $PWD/$out"
printf 'target=%s\nbuild=%s\ndimension=%s\nlines=%s\nrepeats=%s\n' "$target" "$build" "$dim" "$lines" "$repeats" > "$out/settings.txt"
# 每次处理一个场景。Tracy 等待图形端，分位数模式直接在终端显示结果。
for index in "${!scenes[@]}"; do
    name=${scenes[index]}
    scan="$work/$name.bin"
    echo "[$name] D$dim | lines=$lines | replays=$repeats | $target"
    "$build/erx_convert_scan" "${inputs[index]}" "$scan" --dims "$dim" "${options[@]}"
    "$build/$target" "$scan" "$out/$name" "$repeats"
    rm -f -- "$scan"
    if [[ $target == erx_percentiles ]]; then
        # CSV 保留完整精度，终端只展示最常用的列。内层调用时间已经计入父级。
        awk -F, '
            BEGIN {printf "%-42s %10s %11s %11s %11s\n", "Function / phase", "Calls", "P50 (us)", "P95 (us)", "P99 (us)"}
            NR > 1 {
                level = depth[$1]
                depth[$2] = level + 1
                label = sprintf("%*s%s", 2 * level, "", $2)
                printf "%-42s %10d %11.3f %11.3f %11.3f\n", label, $3, $4, $5, $6
            }' "$out/$name.summary.csv"
    fi
done
echo "Completed: $PWD/$out"
