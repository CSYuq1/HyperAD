# Beach D20 低频背景模型实验

使用已有的 trials 开关、Clang Release、native、ThinLTO。当前本机可用 erx-cache 预设。
在仓库根目录运行，需已生成的 Beach D20 seed 23 回放文件，以及装有 NumPy、scikit-learn 的项目虚拟环境。

```bash
cmake --preset erx-cache
cmake --build build/presets/erx-cache -j4 --target erx_fused erx_ema erx_fused_validation erx_ema_validation
ctest --test-dir build/presets/erx-cache -R 'erx_(fused|ema)_parity' --output-on-failure
scripts/benchmarks/erx_ema.sh
```

没有本机预设时可用 `cmake --preset release -B build/ema -DCMAKE_CXX_COMPILER=clang++ -DHYPERAD_ERX_ENABLE_TRIALS=ON`，后续将构建路径替换成 build/ema，并将该目录作为脚本第一参数。脚本第二参数可指定新的结果目录，第三参数为回放文件。默认绑核适用于本机 7800X3D，其他拓扑需调整 OMP_PLACES。

CLion 的 erx_ema 默认跑 40 组，输出 results/erx/clion_ema，重复运行覆盖同名结果。把末尾的 all 换成 B 16 可只测一组。erx_ema_validation 无需参数。完整对照和汇总用上述脚本，原基线使用独立的 erx_fused 6+2。

## 模型时序

前 98 行逐行建模，之后以第 99 行为第一个更新点，每 K 行采样一次，α 固定 0.1。其余行不计算局部统计量，也不补算。所有行都用本行距离做归一化。K 改变模型时间尺度和采样相位，不能把分数变化归因于调度加速。

|方案|线程|更新点行为|
|---|---|---|
|A|6+2|S0 更新并分解后两个线程用新模型评分|
|B|6+2|S1 立即用旧模型评分，S0 先建新模型再用旧模型评分|
|C|8+0|每线程完成本块投影到距离，组长等齐后更新，再归一化|
|D|7+1|七个工作线程各自投影及评分，独立物理核合并统计并更新|
|E|8+1|八个工作线程占八个物理核，更新线程在 CPU 11 与 CPU 3 共享核心|

B 至 E 均按更新前的快照评分，更新从下一行起生效。D/E 的新模型在下一行开始前必须就绪。旧、新模型双缓冲，局部统计单写者发布。C/D/E 仍有行首启动和行末归一化汇合。B 至 E 同 K 应在舍入容差内一致，A1 应复现原版。

## 指标

- 不做缓存预读或小窗口重复，不主动清空 CPU 缓存。每轮从头顺序扫描内存中的完整文件数据。历史区单独建模，未计磁盘、相机或 DMA。新实现历史区串行初始化，原版并行初始化。计时含有效区线程组进入与排空。
- rate.csv 为 5 轮无探针吞吐，summary.csv 取中位数并给出范围。latency.csv 为另外 5 轮，从 P0 或 W0 尝试启动到 S0 或 W0 归一化完成，含行首等待。14870 个样本按最近秩统计，P99.9 约由最慢 15 行决定。D/E 的后台更新若晚于输出，其影响计入下一行等待。
- events.csv 为 2 轮独立阶段时间戳，单位 ns，0 表示该事件未触发。summary.csv 的 thread_us_per_line 是各线程工作时间之和除以有效行数，us_per_call 是非零调用的均值。project、local、merge、ema、llt、center、solve、norm、normalize 分别为投影、局部统计、合并、背景更新、分解、中心化转置、三角求解、距离、归一化。短阶段包含读钟及控制开销。
- threads.csv 区分行首等待和组长汇合等待。wait_pct 为显式等待之和除以阶段回放跨度乘线程数（单线程表仅除以跨度）。含自旋和调度停顿，不含 OpenMP 隐式屏障。D/E 更新线程等待下次采样也计入，最后一次更新完成后没有下次采样，不再记等待。不能直接推算墙钟加速比。
- scores.bin 为末轮完整 FP64 分数。脚本与独立 NumPy 稠密参考逐像素对照，绝对与相对容差均为 1e-9。Beach 掩膜转置后排除历史区，统计 ROC-AUC、AP、各自取背景分数 99% 分位阈值的召回率。仅单场景、单相位，未做独立验证集选参。
