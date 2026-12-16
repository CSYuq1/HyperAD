# ERX 双缓冲混合并行

沿用 [ERX 实验](erx_trials.md) 的 Release 配置与 `HYPERAD_ERX_ENABLE_TRIALS=ON`，无需增加 preset。必须使用 108 波段、D20、seed 23 的同一份回放。以下命令从仓库根目录执行。

```bash
b=build/erx-trials
cmake --build "$b" -j2 --target erx_hybrid erx_pipeline erx_hybrid_validation erx_convert_scan
ctest --test-dir "$b" -R erx_hybrid_parity --output-on-failure
if [ ! -e "$b/d20.bin" ]; then
    "$b/erx_convert_scan" data/beach_dataset/beach_hsi.npy "$b/d20.bin" --dims 20 --seed 23 --normalise
fi
out=results/erx/$(date +%Y-%m-%d_%H-%M-%S)_Beach_hybrid
bash scripts/benchmarks/erx_hybrid.sh "$b" "$out"
.venv/bin/python python/test_speed/summarize_erx_hybrid.py "$out"
```

脚本只调用已有程序。默认使用 OpenMP 的 cores 绑定，复现实验机的物理核顺序时在 bash 命令前加 `OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}'`。不要将所有线程绑到同一个逻辑核。完整实验需要 8 个可用线程，约 0.7 GiB 结果空间。重复运行时指定新目录。

CLion 重新加载后选 erx_hybrid。默认比较 16 个变体，结果位于 build/erx-trials/clion/hybrid。也可用第三个实参只跑一种，例如下面的 local_4+1。CLion 默认在同一进程运行所有组合，前一组闲置的 OpenMP 线程可能短时自旋，正式结果请采用独立进程。

```bash
"$b/erx_hybrid" "$b/d20.bin" "$b/example" local_4+1
"$b/erx_pipeline" "$b/d20.bin" "$b/reference" single
.venv/bin/python python/test_speed/summarize_erx_hybrid.py "$b/example" --reference "$b/reference/single.bin"
```

## 算法与线程

P+S 表示 P 个投影线程与 S 个评分线程，总共 P+S 个线程，两个组长计入各自组内。线程编号 0 到 S−1 是评分组，其余是投影组。每个组按像素下标连续分块。单个 OpenMP 并行区覆盖整个批次，内部用递增的原子序号协调。槽 i 与 i+2 复用同一块内存，评分组长发布完成序号后才能覆盖。所有线程短等待自旋，长等待周期性让出 CPU。组内异常会通知其余线程退出，出错后丢弃该实例。

- ordered 保留原统计顺序。P 组只投影。S0 整行求均值、协方差，再更新 EMA 并分解。
- local 把每个像素块的均值和未归一化离差积移到 P 组。S0 按块大小加权求整行均值，再把块内离差积与块间修正项相加，最后除以 n−1。这里的修正项是每块像素数乘以该块均值与全局均值之差的外积。浮点归约顺序有变化。
- 两种模式都由 S0 按行更新唯一背景。S 组共享只读均值和 Cholesky 因子，各自进行中心化、前代和距离计算。所有距离就绪后由 S0 进行整行标准化。预热时只更新背景。

## 指标口径

每个独立进程每组合计 5 次无探针吞吐、5 次逐行延迟、2 次全阶段诊断。每次重建检测器，预热后排空，再测全部有效行。计入正式批次的启动和排空，排除文件读写、初始化与预热。整批速率取中位数。延迟按所有有效行取均值与最近秩 P50、P95、P99，单位 μs。数据是内存饱和回放，不代表真实传感器的固定行频。

- summary.csv 的端到端延迟从 P0 准备提交行开始到 S0 出分为止，计入等空槽。start_to_score_p50 从获得空槽开始。exact 和 max_abs 对比单线程逐像素 AOT。每个进程保存末次诊断回放的完整分数。汇总时使用绝对和相对容差各 1e-9。
- stages.csv 的 projection_group 和 scoring_group 是两组分别取得槽到完成本组工作的墙钟时间，包括内部同步。producer_wait_free、consumer_wait_ready 分别是 P0 等空槽和 S0 等投影。producer_join、consumer_join 是组长等助手完成的时间，已在组耗时中。单线程组的 join 仅反映仪表和控制开销。其它字段按投影、统计或合并、EMA、分解、求解与范数、标准化分列。slowest_worker 是每行组内耗时最大值。
- workers.csv 中 P0、S0 为组长。助手的 wait 从进入本轮到组长通知开始，可能包含前一行收尾、对方组工作和本行串行阶段。active_until_done 包含组长自己的前置工作，排除收尾同步和标准化。各线程等待区间可以重叠，不能将它们相加作为总延迟。
- 每组原始目录中 rate.csv 为每轮速率，latency.csv 和 events.csv 为单调时钟纳秒时间戳，未触发事件为 0。全阶段时钟读取会引入开销，阶段百分位数不应相加或直接换算吞吐。
