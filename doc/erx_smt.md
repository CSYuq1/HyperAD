# ERX 融合 SIMD 的 SMT 分组实验

继承 [融合流水线](erx_fused.md) 的连续等分、局部统计、双槽、按行更新、融合转置中心化及 SIMD 评分。独立程序 erx_smt 将线程容量扩至 14 个生产者、6 个评分者，合计最多 16 个线程。沿用原有轮询及每 4096 次轮询让出执行的策略。未添加软件预取，未更改硬件预取设置。输入为已载入内存的 Beach D20、seed 23、108 波段，计时排除磁盘读取。

## 实验设计

- 原程序 erx_fused 的 6+2-base 是配对基线，7+1-base 为对照。新程序也跑 6+2 和 7+1，检查扩大工作区和新增绑核检查的影响。
- 8+2、10+2、12+2 保持评分独占两个物理核，逐步增加投影使用的同核线程。14+1 让评分独占一个物理核。
- 14+2、13+3、12+4 分别测同类优先 same 和跨组优先 mix，共享投影与评分的物理核数分别为 0/2、1/3、0/4。10+6 仅测同类优先。13+3 两组均为奇数，至少有一个核需要共享。
- 从 layouts.txt 读取每行组名后的 CPU 顺序，先 S0 到最后一个评分线程，再 P0 到最后一个生产线程。脚本要求 Linux 逻辑 CPU i 和 i+8 共享物理核，i 为 0 到 7。OpenMP 每个 place 仅一个逻辑 CPU。新程序计时前另起同规模并行区，记录实际 CPU 与亲和集合大小，脚本逐项检查。原程序只通过同样的环境变量绑定。
- 每轮轮换起始配置，七轮独立进程。每进程五次无探针吞吐回放，另测五次提交到出分延迟及两次全线程事件。每次先排空预热行。延迟从 P0 等空槽前开始，直到 S0 完成出分，包含排队。阶段及线程统计与原融合版口径相同。

## 运行

在仓库根目录复用既有 Release 实验树及 d20.bin，数据生成见 [预取实验](erx_prefetch.md)。

```bash
b=build/erx-trials
cmake -S . -B "$b" -DCMAKE_BUILD_TYPE=Release -DHYPERAD_ERX_ENABLE_AOT=ON \
    -DHYPERAD_ERX_ENABLE_TRIALS=ON -DHYPERAD_BUILD_BENCHMARKS=ON -DBUILD_TESTING=ON
cmake --build "$b" --target erx_smt erx_smt_validation erx_fused erx_pipeline -j2
ctest --test-dir "$b" -R erx_smt_parity --output-on-failure
bash scripts/benchmarks/erx_smt.sh "$b"
```

CLion 配置 erx_smt 默认运行 12+2。单独切换配比时需要同时根据 layouts.txt 更新 OMP_PLACES。下面的命令单独运行 12+4-mix。

```bash
OMP_PROC_BIND=close OMP_PLACES='{4},{5},{6},{7},{12},{13},{14},{15},{0},{1},{2},{3},{8},{9},{10},{11}' \
    "$b/erx_smt" "$b/d20.bin" "$b/smt-example" 12+4
```

## 结果

结果目录在启动时打印。summary.csv 的 lines_s 为全部 35 次速率中位数，paired_gain_pct 为同轮进程速率中位数相对原版 6+2 增益的中位数，wins 为胜场数。时延使用最近秩分位数，单位微秒，p999 表示 P99.9。paired.csv 保留七轮独立数据。stages.csv 的 max 表示逐行取组内最长耗时后再统计。workers.csv 的 wait 对 P0 为等空槽，对 S0 为等发布，对助手为等派发。join 为组长等汇合。各阶段存在重叠，不能直接相加。

每个进程的最后一次回放保存 scores.bin，与单线程 AOT 和原版 6+2 分别按相对与绝对容差 1e-9 核验。汇总另检查线程数、时间顺序、跨组发布和双槽复用。
