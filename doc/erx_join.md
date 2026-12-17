# B16 汇合实验

原始基准为 erx_ema B 16。新实验保持 D20、seed 23、FP64、α=0.1 和 K=16。前 98 行只用于逐行建模。从第 99 行开始，每隔 16 行选一行进行统计。评分始终使用该行更新前的背景快照，下一行须看到新版本。

## 复现

从仓库根目录运行，使用当前机器已有的 erx-cache 预设，与 B16 的工具链和优化配置一致。没有本机预设时可改用 `cmake --preset release -B build/join -DCMAKE_CXX_COMPILER=clang++ -DHYPERAD_ERX_ENABLE_TRIALS=ON`，同步替换下方构建目录。

```bash
cmake --preset erx-cache
cmake --build build/presets/erx-cache -j4 --target erx_ema erx_join erx_ema_validation erx_join_validation
ctest --test-dir build/presets/erx-cache -R 'erx_(ema|join)_parity' --output-on-failure
scripts/benchmarks/erx_join.sh build/presets/erx-cache
```

脚本可继续传入新结果目录及 Beach 回放文件，默认使用 build/erx-trials/d20.bin。逐像素数值对照用 .venv 中的 NumPy 和原 EMA 汇总模块。已有数据可用 `OPENBLAS_NUM_THREADS=1 .venv/bin/python python/test_speed/summarize_erx_join.py 结果目录 build/erx-trials/d20.bin` 重算。

CLion 配置 erx_join 默认运行 all，写入 results/erx/clion_join，重复执行会覆盖同名输出。末尾参数可换为 A、B、C、D、E 或 spin。erx_join_validation 不需参数。完整对照请用脚本独立启动原始 erx_ema B 16 和各方案。

## 调度

|标识|独立改变的部分|
|---|---|
|B16|原始 6+2、双槽，S0 负责模型、汇合与归一化|
|A|投影组按 1、2、4 的跨度树形汇合，更新行并行合并相邻样本的均值及离差积|
|B|评分组用原子到达序号决定最后到达者，后者完成整行归一化并释放槽位。S0 发出下一行评分指令前检查上行已释放|
|C|投影组每人初始四个小块，先领自己的再按环序取其他队列的未领任务。更新行按 24 个固定空间块的顺序合并|
|D|四槽环，六个投影线程独立推进。S0、S1 分别等对应三个分块，更新行 S0 等齐六块。S0 仍按行序归一化后释放槽位，S1 在版本边界等新模型|
|E|6+2 加一个 SMT 更新线程，先尝试短自旋，128 次失败后限时等待信号量。下一行 S0 等待版本发布|
|spin|E 的控制组，更新线程持续轮询同一信号量，定期 yield|

本机 OpenMP 前八个位置绑定不同物理核心，更新线程在 CPU 11，与 CPU 3 的 P5 共享核心。其他 CPU 拓扑需设置 OMP_PLACES。E 和 spin 共同改变了 B16 的线程分工，休眠收益应在这两组之间比较。

## 统计口径

每组 7 个独立进程，顺序轮换。每个进程在内存中顺序扫描全幅输入，不主动预热有效区，不冲刷全部缓存，不循环使用小窗口。计时包含有效区并行启动和排空，不包含历史区、文件 I/O 和相机到达间隔。

- summary.csv 汇总 35 轮无探针吞吐中位数、另 35 轮共 104090 行的延迟均值和最近秩分位数。延迟从 P0 尝试处理本行到归一化结束，包含等待空槽。D 无统一投影组长，取六个生产者最早尝试时刻。runs.csv 保留每个进程的独立结果。
- stages.csv 是 14 轮阶段回放的每行累计线程时间，单位 μs。project、local、merge、ema、llt、center、solve、norm、normalize、dispatch 依次为投影、局部统计、合并、背景更新、分解、转置中心化、三角求解、距离、全行标准化和任务调度。投影与统计的时间包含分块边界等控制成本，C 还包含不同大小小块的临时矩阵调整。各项含读钟成本，不应相加作为墙钟延迟。
- threads.csv 逐线程给出启动等待、汇合等待、版本等待的每行均值，以及处理块数、尝试限时等待次数。B 将前一行的部分汇合等待转移到下一行启动。E 和 spin 的更新线程等待包含两次更新之间的空闲。等待占比按阶段回放总跨度和线程数归一，main8_wait_pct 排除第九个线程。自旋、调度停顿和睡眠都可能落入等待段，不代表操作系统阻塞率。
- run-*/方案/ 下包含各轮 rate.csv、latency.csv、events.csv 和末轮 scores.bin。原基线事件为绝对时间戳；新实验 submit、active、finish 为时刻，其余耗时字段为累计 ns。原始历史区哨兵和全部有效分数对照独立稠密参考，绝对和相对容差均为 1e-9。
