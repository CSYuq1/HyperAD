# Local 4+1 分块实验

沿用 [混合并行](erx_hybrid.md) 的实验开关、D20、seed 23、108 波段和有序双缓冲。P0–P3 各自投影并求局部统计，P0 汇合，S0 合并、更新模型、分解并评分。每个变体单独运行。

| 名称 | 生产组 | 评分组 |
| --- | --- | --- |
| local_4+1 | 原 erx_hybrid 的等分 | 原实现 |
| control | 新程序固定 4+1，等分 | 列主序中心化、求解与范数 |
| fused | 同 control | 8×8 和 4×4 小块转置后沿像素减均值，直接写入行主序 RHS，Eigen 原位求解和范数 |
| balanced | 连续加权分区，按实际块长合并 | 同 control |

balanced 对 32 像素以上的行给三名助手各约 24.5%，取最近偶数，P0 接收余量。Beach 的 452 个像素分为 122、110、110、110。权重在本机固定绑核下标定，换机器要重新验证。更窄的行保留等分。fused 对剩余 4 个像素走 4×4 小块，不足 4 个直接逐像素处理。两个优化无法叠加。

## 复现

从仓库根目录执行。已有相同配置和输入时可跳过配置或转换。

```bash
b=build/erx-trials
cmake -S . -B "$b" -G Ninja -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_BUILD_TYPE=Release -DHYPERAD_ENABLE_TRACY=OFF \
    -DHYPERAD_ERX_ENABLE_TRIALS=ON -DBUILD_TESTING=ON -DHYPERAD_BUILD_BENCHMARKS=ON
cmake --build "$b" -j2 --target erx_local41 erx_local41_validation erx_pipeline \
    erx_hybrid erx_hybrid_validation erx_convert_scan
ctest --test-dir "$b" -R 'erx_(local41|hybrid)_parity' --output-on-failure
if [ ! -e "$b/d20.bin" ]; then
    "$b/erx_convert_scan" data/beach_dataset/beach_hsi.npy "$b/d20.bin" --dims 20 --seed 23 --normalise
fi
out=results/erx/$(date +%Y-%m-%d_%H-%M-%S)_Beach_local41
OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}' bash scripts/benchmarks/erx_local41.sh "$b" "$out"
.venv/bin/python python/test_speed/summarize_erx_local41.py "$out"
```

脚本只调用已构建的程序，拒绝覆盖旧结果目录。上面的 CPU 顺序用于本机复现，其他机器可去掉 OMP_PLACES 赋值，默认按 cores 绑定。CLion 选已有 Release 配置，加上实验开关，重新加载后运行 erx_local41。默认从 build/erx-trials/d20.bin 读取，覆盖 build/erx-trials/clion/local41 下的同名输出。末尾可追加 control、fused 或 balanced 只测一项。

## 计时和校验

正式实验先跑单线程逐像素 AOT 参考，再将四组以平衡顺序交错运行 12 轮。每个独立进程每次重建模型，预热后分别记录 5 次无探针吞吐、5 次延迟、2 次完整阶段事件。计入正式批次填充和排空，排除读文件与初始化。延迟从 P0 等空槽到 S0 出分，start_to_score 从 P0 获得槽开始。所有分位数按原始样本计算，重叠阶段不能直接相加。

- summary.csv 给出所有无探针速率的中位数、延迟分布和分数误差。配对增幅先取各进程的速率中位数，再取同轮比值的中位数。exact、max_abs 以单线程为参考，max_abs_vs_local 以首轮原版为参考。
- stages.csv 给出生产组、评分组、等待、归约、EMA、分解、中心化与求解、范数、标准化等耗时，单位为微秒。原版仅有 center_solve 合计，使用 control 观察拆分。新程序的 prepared 标记对 P 代表投影完成，对 S0 代表中心化完成。
- workers.csv 给出逐线程等待和工作分布。completion_spread 是同一行四个完成时间的极差，work_spread 是四个工作时长的极差。leader_wait_for_work 是 P0 完成到最后一个分块完成的时间，join_tail 是其后到 P0 汇合的间隔。handoff 从 S0 和生产分块均就绪到 S0 开始计算。
- paired.csv 和 order.txt 保留各进程速率中位数及运行顺序。各进程的 scores.bin 为末轮完整分数，汇总检查相对和绝对容差各 1e-9、槽复用和出分顺序。CTest 独立覆盖原版对照、尾块、跨批预热和线程异常。
