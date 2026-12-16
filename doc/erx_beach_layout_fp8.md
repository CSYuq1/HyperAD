# Beach BIL 与 FP8 对照

沿用 [ERX 实验构建](erx_trials.md) 的 `HYPERAD_ERX_ENABLE_TRIALS=ON`、Release、Clang 和 `build/erx-trials/d20.bin`。所有命令从仓库根目录执行。CLion 的 erx_layout、erx_fp8 已填好运行参数，前者默认 4 线程。

```bash
b=build/erx-trials
data=data/beach_dataset
cmake --build "$b" -j3 --target erx_beach_variants erx_layout erx_fp8 erx_beach_validation
ctest --test-dir "$b" -R erx_beach --output-on-failure
# 只在两个派生文件都不存在时生成。程序拒绝覆盖。
if [ ! -e "$data/beach_hsi_bil.npy" ] && [ ! -e "$data/beach_hsi_fp8_e4m3fn.npy" ]; then
    "$b/erx_beach_variants" "$data/beach_hsi.npy"
fi
out=results/erx/$(date +%Y-%m-%d_%H-%M-%S)_Beach_bil_fp8
mkdir -p "$out"
for n in 1 2 4 8; do
    OMP_NUM_THREADS=$n OMP_PROC_BIND=close OMP_PLACES=cores \
        "$b/erx_layout" "$b/d20.bin" "$out/t$n" "$data/beach_hsi_bil.npy" > "$out/t$n.csv"
    cmp "$out/t$n/direct.bin" "$out/t$n/bil.bin"
done
"$b/erx_fp8" "$data/beach_hsi_fp8_e4m3fn.npy" "$out/fp8" > "$out/fp8.csv"
```

## 布局实验

转换器只接受当前 Beach 的 NPY v1 固定头、尺寸和字节序。两个派生文件均直接来自原始文件。BIL 保留 FP32，按 [3072 行, 108 波段, 452 像素] 排列。测速时与原有扫描回放一样在计时前转为 double。只比较 D20 seed 23。原有 direct 和 pixel 接收 [行, 像素, 波段]。bil 接收 [行, 波段, 像素]，每次连续读 8 个像素，尾块读 4 个，输出转置、线程调度和同步在计时内。BIL 同时更改输入布局、输出写法及分块方式。

## FP8 实验

beach_hsi_fp8_e4m3fn.npy 保持 [452 像素, 3072 行, 108 波段]。NumPy dtype 为 uint8，每个字节表示 E4M3FN 位模式，不能直接当整数光谱使用。符号位为最高位，指数 e 占中间 4 位，尾数 m 占低 3 位。绝对值在 e=0 时为 m/512，其他有限值为 (1+m/8) × 2^(e-7)。0x7f 和 0xff 保留为 NaN。输入离线编码采用最近偶数舍入，有限范围 ±448。分数文件 fp8_*.bin 为不含头的同格式字节，形状 [2974 行, 452 像素]，与转置后从第 99 行开始的标签对应。

FP8 程序独立、单线程。投影权重在初始化时按项目 seed 23 生成并舍入，full 跳过投影。输入、权重、双累加器、均值、协方差、EMA、分解、前代、范数、归一化和分数均为 E4M3FN。初始化时用 double 建立二元运算及平方根查表。逐行处理不转回宽浮点，索引、计数器、计时和离线指标使用普通宽度。CPU 测得的是软件模拟吞吐，不代表原生 FP8 指令性能。

为降低归约溢出风险，452 个样本补零至 512，以逐级舍入的二元平均归约，再乘舍入后的 512/452 或 512/451。平方和也采用树形归约。每次运算溢出饱和。原版的 1e-5 正则项舍入为零。首次分解先不加载，遇非正主元后，从 1/64 起翻倍增加本行的对角加载，最大 448，再失败即报错。分解不回写背景。标准差为零时该行输出零。CSV 记录发生加载的行数、重试次数、最大加载量、零标准差行数。加载和退化处理会影响检测结果，不能单独归因给精度。
