#!/usr/bin/env bash
# CLion 选择 ERX Run 即可运行。平时只改下面四行，不需要填写程序参数。
set -euo pipefail

# mode 可选值
#   latency     输出 P50、P95、P99，无需打开 Tracy
#   tracy       记录调用时间线，启动后 60 秒内用 Tracy 连接 127.0.0.1
#   throughput  测多维度吞吐量，默认遍历 5,10,20,30,40,60,80,full
#   syscall     用 strace 测系统调用，默认测 5,20
mode=latency
dataset=Beach  # Beach、Synthetic、SNP、AVIRIS-NG 或 all（清单中的所有场景）
lines=512      # 至少 99 行，前 98 行用于预热。full 表示读取完整场景
repeats=3      # 每个场景的回放次数，填正整数

# latency 和 tracy 的投影维度取自构建目录的 CMake ERX_DIM。
# 需要换 Tracy 后端或指定构建目录时，查看 erx_tracy.sh 开头的配置。

# 文件路径由数据集清单提供。进入脚本目录后，从任何工作目录启动都可以。
cd "$(dirname -- "$0")"
args=(--dataset "$dataset" --lines "$lines" --repeats "$repeats")

# 每种模式自动选择对应的程序。只有 tracy 模式需要打开 Tracy 图形端。
case "$mode" in
    latency)    exec bash erx_tracy.sh --target erx_percentiles "${args[@]}" ;;
    tracy)      exec bash erx_tracy.sh "${args[@]}" ;;
    throughput) exec bash erx_throughput_batch.sh "${args[@]}" ;;
    syscall)    exec bash erx_syscall_latency.sh "${args[@]}" ;;
    *) echo "无法识别测试模式 $mode" >&2; exit 1 ;;
esac
