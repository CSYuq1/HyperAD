# ERX 融合 SIMD 双缓冲预取实验

复用 [原融合版](erx_fused.md) 的 D20、seed 23、108 波段、按像素等分和单线程 Eigen。6+2 表示 6 个生产者和 2 个评分者，7+1 为对照。original 直接调用 erx_fused，off 在 erx_prefetch 内关闭软件预取。实验模式互斥。所有提示均为只读，按 64 字节缓存行覆盖有效区间。Clang 在本机生成 prefetcht1，提示不保证填充时刻或驻留层级。

|方案|触发点和范围|参数|
|---|---|---|
|A|每个生产者完成本行局部统计后、报告完成前，请求未来第 k 行中自己的整个分块|1、2、4 行|
|B|每个生产者投影后、局部统计前，请求下一行自己分块的前 k 个像素|4、16、32 像素|
|C|块内处理像素 j 前，请求 j+k 的全部波段，尾部沿用原循环|2、4、8、16、32 像素|
|D|本行开始时分奇偶两队，线程 r 等 r−2 发完提示后再请求自己分块的前 k 个像素，发完即可投影|4、16、32 像素|
|E|评分组长 S0 收到本行后，在合并统计前请求投影结果前 k 个像素|32、128、452 像素|

A 和 B 需要未来输入已到达且只读，不能跨回放批次。在线采集若需要额外等行，必须把采集等待计入端到端延迟。B、D、E 调节的是覆盖范围。A 的提示在发布前发出，可能与上一行评分重叠，但没有强制与中心化同步。

## 复现

从仓库根目录执行，沿用已有 Release 构建树和 Python 环境。绑核列表适用于本次机器，异机应按物理核拓扑调整。CLion 的 erx_prefetch 运行配置默认回放 6+2 全部距离，单独测一组可在两个路径后追加 7+1 A2。

```bash
b=build/erx-trials
cmake -S . -B "$b" -DCMAKE_BUILD_TYPE=Release -DHYPERAD_ERX_ENABLE_AOT=ON \
    -DHYPERAD_ERX_ENABLE_TRIALS=ON -DBUILD_TESTING=ON -DHYPERAD_BUILD_BENCHMARKS=ON
cmake --build "$b" -j2 --target erx_prefetch erx_prefetch_validation erx_fused erx_pipeline erx_convert_scan
ctest --test-dir "$b" -R erx_prefetch_parity --output-on-failure
if [ ! -e "$b/d20.bin" ]; then
    "$b/erx_convert_scan" data/beach_dataset/beach_hsi.npy "$b/d20.bin" --dims 20 --seed 23 --normalise
fi
export OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}'
out=results/erx/$(date +%Y-%m-%d_%H-%M-%S)_Beach_prefetch
bash scripts/benchmarks/erx_prefetch.sh "$b" "$out"
bash scripts/benchmarks/erx_prefetch_perf.sh "$b" "$out"
```

## 读结果

- screen 为正反两轮筛选，按每个方案十次吞吐中位数选距。run 为轮换顺序的七轮复测。summary.csv 的 lines_s 是所有无探针回放的中位数。gain_pct 先在同一轮比较进程内中位数，再对比值取中位数。paired.csv 保留每轮结果。
- 延迟与吞吐分开测量。每次排空预热行后从 P0 等空槽前计至 S0 完成出分，包含排队。分位数按所有有效行最近秩计算，单位微秒。未扣除长尾。
- stages.csv 和 workers.csv 沿用原版事件。max 是逐行取组内最大值后再统计。P0 等空槽，S0 等发布，助手等派发。join 表示组长等组员。阶段并发，不能相加。C 和 D 计入投影，A 和 B 计入局部统计，E 计入合并。hint 反映发出提示的耗时，D 另计 wave_wait。C 不在像素内额外读钟。
- perf 脚本要求 AMD Zen 4 对应事件、IBS 权限和非 PIE 二进制。每个入选配置独立采样三次。stat 控制管道在首次回放后启用，含 12 次完整回放和预热，按总行数折算，三轮取中位数。原版无控制管道，只对比 IBS，计数器以 off 为对照。cache.csv 中 L2 数据请求未命中为访问减命中，dram_demand_line 仅为近端 DRAM/IO 需求填充，不能换算成总带宽。最后一列为 L2 预取在 L2 和 L3 均未命中。
- loads.csv 按同一二进制的 nm 符号区间筛选 IBS 加载样本，合并三轮统计 RAM 和 HitM 样本占比及 weight 分位数，单位周期。采样覆盖整个进程，原版包括带计时回放。样本占比与硬件计数的未命中率口径不同。HitM 提示其他核心持有已修改缓存行，生产者向消费者正常传递数据也会产生该事件。低样本量的条件分位数仅作参考。
