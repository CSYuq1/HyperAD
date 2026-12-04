#!/usr/bin/env bash
# Build an ERX profiling target, convert the selected scenes, and replay one scan at a time.
set -euo pipefail
cd "$(dirname -- "$0")/../.."
dataset=Beach
target=erx_eigen_tracy
lines=512
repeats=1
build=
manifest=scripts/benchmarks/erx_datasets.tsv
die() { printf '%s\n' "$*" >&2; exit 1; }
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

# Prefer an existing CLion Release build. Never change the user's selected projection dimension.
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
dim=$(sed -n 's/^ERX_DIM:[^=]*=//p' "$cache")
[[ $dim =~ ^[1-9][0-9]*$ ]] || die "Missing ERX_DIM in $cache"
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
for index in "${!scenes[@]}"; do
    name=${scenes[index]}
    scan="$work/$name.bin"
    echo "[$name] D$dim | lines=$lines | replays=$repeats | $target"
    "$build/erx_convert_scan" "${inputs[index]}" "$scan" --dims "$dim" "${options[@]}"
    "$build/$target" "$scan" "$out/$name" "$repeats"
    rm -f -- "$scan"
    if [[ $target == erx_percentiles ]]; then
        cat "$out/$name.summary.csv"
    fi
done
echo "Completed: $PWD/$out"
