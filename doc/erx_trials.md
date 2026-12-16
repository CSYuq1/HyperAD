# ERX 三组独立实验

开启 `HYPERAD_ERX_ENABLE_TRIALS` 即可。需要 OpenMP，只有线程实验和联合正确性测试链接它。三个测速程序使用项目的 native 和 IPO 配置。以下命令从项目根目录执行，转换文件只需创建一次。

```bash
b=build/erx-trials
cmake -S . -B "$b" -G Ninja -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_BUILD_TYPE=Release -DHYPERAD_ENABLE_TRACY=OFF \
    -DHYPERAD_ERX_ENABLE_TRIALS=ON
cmake --build "$b" -j3 --target erx_blocks erx_storage erx_threads \
    erx_convert_scan erx_trials_validation hyperad_tests
ctest --test-dir "$b" --output-on-failure
for d in 20 40 80; do
    "$b/erx_convert_scan" data/beach_dataset/beach_hsi.npy "$b/d$d.bin" \
        --dims "$d" --seed 23 --normalise
done
```

CLion 在 Release 配置的 CMake 选项里追加 `-DHYPERAD_ERX_ENABLE_TRIALS=ON` 并重新加载。三个运行配置默认读取上述 d20.bin。更换维数时同步更换输出目录，避免覆盖同名文件。线程配置默认 4 线程，可在环境变量里改。

```bash
out=results/erx/$(date +%Y-%m-%d_%H-%M-%S)_trials
mkdir -p "$out"
"$b/erx_blocks" "$b/d20.bin" "$out/blocks" > "$out/blocks.csv"
for n in 1 2 4 8; do
    OMP_NUM_THREADS=$n OMP_PROC_BIND=close OMP_PLACES=cores \
        "$b/erx_threads" "$b/d20.bin" "$out/t$n" > "$out/t$n.csv"
done
for d in 20 40 80; do
    "$b/erx_storage" "$b/d$d.bin" "$out/d$d" > "$out/d$d.csv"
    "$b/erx_storage" "$b/d$d.bin" "$out/p$d" --projected > "$out/p$d.csv"
done
```

每种实现独立重置并回放 5 轮，CSV 输出每轮的平均行耗时和吞吐量。计时排除文件读写、初始化和预热。分数文件为最后一轮的行优先 double，Beach 默认跳过前 98 行的 -12345。评估时将 beach_mask.npy 转置为 [行, 像素] 并跳过相同行。

- **erx_blocks** 比较逐像素、直接整行、4 和 8 像素分块。两次转置均计时。用 `objdump -Cd -Mintel "$b/erx_blocks"` 查看 AotBlock 的 block 和 transpose。
- **erx_threads** 先运行 Eigen 内部并行策略，再分别对普通 Eigen 稀疏投影和两种原始 AOT 投影显式分区。后者关闭 Eigen 嵌套并行，标准错误打印实际团队大小。所有分区完成后才更新背景。
- **erx_storage** 默认压缩原始输入，测解码、投影和评分。加 `--projected` 时离线预投影，仅测解码与后续动态维度 ERX，两种口径单独比较。FP64 对照直接读取，FP32、FP16、UINT8 逐行解码为 double。UINT8 用预热行逐通道 min/max 校准，超界饱和，常量通道保持校准值。编码在计时外。D20 FP32、D40 FP16、D80 UINT8 的投影载荷均为每像素 80 字节，未计校准表。程序保留 FP64 参考数据，载荷大小不能代表进程峰值内存。
