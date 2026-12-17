# 融合 SIMD 流水线的线程配比

以 [Local 4+1](erx_local41.md) 的 erx_local41 fused 为外部基线。新程序 erx_fused 独立实现 4+1、5+1、4+2、6+1、5+2、4+3、7+1、6+2、5+3、4+4。新 4+1 用于观察通用线程实现的额外影响。每组前一个数字是生产线程数，后一个是评分线程数，均含组长。

P0 等待可用槽后派发。各生产线程按连续像素区间投影并计算局部统计，P0 汇合并发布给 S0。S0 合并统计、更新唯一背景并完成 Cholesky 分解，随后各评分线程共享只读均值与因子，独立执行融合转置和中心化、行主序三角求解与范数计算。S0 等待全部分数，再对整行标准化和释放槽。两组分别按 floor(n × i / 组大小) 切分，块长最多差一个像素。没有加权分区。评分块使用 8×8 和 4×4 转置以及不足四个像素的尾部处理。

## 运行方式

复用上面的 Release 实验配置和 build/erx-trials/d20.bin，要求 108 波段、D20、seed 23。编译器和依赖不变。命令从项目根目录执行。

```bash
b=build/erx-trials
cmake -S . -B "$b" -DHYPERAD_ERX_ENABLE_TRIALS=ON -DBUILD_TESTING=ON -DHYPERAD_BUILD_BENCHMARKS=ON
cmake --build "$b" -j2 --target erx_fused erx_fused_validation erx_local41 erx_pipeline
ctest --test-dir "$b" -R erx_fused_parity --output-on-failure
out=results/erx/$(date +%Y-%m-%d_%H-%M-%S)_Beach_fused
OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}' bash scripts/benchmarks/erx_fused.sh "$b" "$out"
.venv/bin/python python/test_speed/summarize_erx_fused.py "$out"
```

上面的物理核顺序用于复现本机实验，其他机器可省略 OMP_PLACES 赋值，默认按 cores 绑定。S0 开始的评分线程排在生产线程之前，改变评分组大小也会改变生产线程的绑核。CLion 重新加载后选 erx_fused，默认回放十组到 build/erx-trials/clion/fused。可追加第三个参数如 6+2，仅回放一组。相同目录会覆盖对应配置的旧结果。正式脚本只回放已构建程序，要求新目录。

## 输出和计时

脚本轮换 11 种程序配置的执行顺序，每种在每个位置各出现一次。每个进程依次完成 5 轮无事件吞吐、5 轮轻量延迟和 2 轮全阶段事件，吞吐和延迟交替采集。每轮重建模型，预热后计时，包含有效区间的填充和排空，不含文件读写、初始化与预热。使用内存饱和回放，单行延迟从 P0 等空槽到 S0 出分，包括排队。各时间统计单位为微秒，p999 表示 P99.9，采用所有对应原始样本的最近秩。

- summary.csv 为各组总体速率中位数、逐行延迟和误差。paired.csv 为每进程结果。paired_gain_pct 以同一轮外部基线为分母，先求进程内速率中位数之比，再跨轮取中位数。
- stages.csv 提供两组墙钟、等待和计算阶段。max 后缀表示先逐行取组内最长工作时长。parallel_score 从分解完成到评分汇合。join_tail 从最后一个组员完成到组长确认，已包含在 join 中。组间并行，不能将各分位数相加。
- workers.csv 逐线程统计。P0 的 wait 为等待空槽，S0 为等待投影发布，助手为等待组长派发。组长另有 join。单人组的 join 仅为控制与读钟开销。事件 prepared 在生产者表示投影完成，在评分者表示中心化完成。
- CTest 直接运行 C++ 对照，覆盖跨批预热、非整除行宽和异常退出。汇总逐进程检查末轮 scores.bin 与原融合版和单线程 AOT 的差异，相对和绝对容差均为 1e-9，并核对双槽复用及组间交接。
