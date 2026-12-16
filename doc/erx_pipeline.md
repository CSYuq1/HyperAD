# D20 逐像素 AOT 双缓冲实验

使用 [现有实验构建](erx_trials.md) 和完整的 Beach D20 seed 23 回放。CLion 在 Release 配置中启用 `-DHYPERAD_ERX_ENABLE_TRIALS=ON`，重新加载后选择 erx_pipeline。默认读取 build/erx-trials/d20.bin，结果写入 build/erx-trials/clion/pipeline。

```bash
b=build/erx-trials
cmake --build "$b" --target erx_pipeline erx_pipeline_validation
ctest --test-dir "$b" -R erx_pipeline_parity --output-on-failure
out=results/erx/$(date +%Y-%m-%d_%H-%M-%S)_pipeline
mkdir -p "$out"
for mode in single pipeline omp2 omp4 omp8; do
    OMP_PROC_BIND=close OMP_PLACES=cores "$b/erx_pipeline" "$b/d20.bin" "$out" "$mode" > "$out/$mode-rate.csv"
    cmp "$out/single.bin" "$out/$mode.bin"
done
```

## 数据路径

single 与 omp2/4/8 直接调用已有检测器和逐像素投影。pipeline 在一次 OpenMP 并行区里使用两个线程，线程 1 逐行投影，线程 0 按输入顺序更新背景并评分。每个槽持有 20 × 像素数个 double。原子标志按 release/acquire 交接所有权。评分结束前不能复用该槽。短等待自旋，长等待周期性让出 CPU。需要两个可用线程，禁止在受限的单线程 OpenMP 团队内调用。

评分表达式在独立头文件里按原固定维度版本实现，以便直接使用投影槽。后续若修改 FixedEigenErx 的评分逻辑，应同步检查新实现并运行一致性测试。单个对象按顺序接收连续批次，批次结束后排空并保留背景状态。异常终止后应丢弃对象。

## 计时口径

- 每次回放重建背景，先处理并排空 98 条预热行，再处理全部 2974 条出分行。文件读写和初始化均不计时。测吞吐量时只在整批前后读时钟，计入流水线填充和排空。标准输出 CSV 里的 us_per_line 是平均输出间隔。
- 每轮另跑逐行计时回放。模式名.csv 保存相对本轮第一条评分行提交时刻的纳秒时间戳。submit 表示生产者准备提交该行，start 表示取得空槽后即将投影，finish 表示该行分数已写完。同步版本 submit 与 start 相同。finish − submit 包含背压，finish − start 排除空槽等待。两者均排除采集、磁盘和外部排队。
- 这是内存持续饱和回放。没有模拟特定传感器行频。每个模式独立进程有利于排除上一轮工作线程的干扰。不带模式参数时运行全部对照。模式名.bin 为最后一次回放全部分数，格式与旧版一致。
