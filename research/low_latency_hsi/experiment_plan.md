# 流式高光谱异常检测实验计划

## A–E 基线

| 编号 | 算法与对照 | 状态和输出 |
|---|---|---|
| A | Reed–Yu 全图 RX 离线参考；另外保留固定训练背景的逐行完整 RX。HyperAD 原版 ERX 按论文配置，安装环境固定投影种子、核对两种扫描方向的标签索引 | 全图统计只用于回顾性质量上限。ERX 当前行更新后打分，记录暖机和可选行标准化 |
| B | 全维 C++/NumPy 逐行 RX，上一行背景，SYRK + Cholesky，与 ERX 式当前行更新、滑动窗口、不同发布节拍对照。对过少/异常训练样本设置可审计的门控 | 统计版本、条件数、数据年龄；单核 CPU SIMD，CUDA TRSM 预分配版本、Graph、融合版本。更新工作者做 FP64 参照和 FP32 路径检查 |
| C | 固定波段、PCA、SRP 以及剩余能量辅助。维数 5、8、16、32、64、全维，三至五随机种子。对同输入单独比较 CCSDS 123 或 JPEG-LS 的编解码路径 | 拟合正常训练段，直接在 $k$ 维中打分。特征放在 H2D 前和相机链路前分开实验，记录实际剪裁/量化字节 |
| D | 与 B 同一快照和阈值，测完整 SIMD/库基线、逐分量和分块 4/8/16 检查、物理顺序/可编程顺序、区间上界和统计提前停止。CUDA 先比较 warp 掩码，随后评估分段与 compaction | 记录逐样本判定、首次越界分量、证书/完整分数/外部报警三个时刻、未终止比例。统计退出单独报质量及预算 |
| E | 在相机或采集板上校准得到 8–32 维特征，附分谱组残差和量化区间。服务器逐行粗筛，疑难候选、随机抽检和漂移告警触发原谱确认。起步用 CPU 模拟端侧，再移到 FPGA/可编程采集卡 | 原始数据用带行号的循环缓存，特征携模型版本和校准版本。测任何提前发布的证书、确认通信往返、缓存命中、队列超时和最终事件时间 |

E 的全谱应来自同一次曝光。原始缓存最短保留时间覆盖量化/投影、传输、粗筛、回程请求及调度尾部，容量用“有效字节率 × 保留时间”再加突发余量。粗筛只在接收端存在且没有相机端原谱数据时，先确认今天的 SDK 支持什么；MROI 模式未读出的波段无法从同一原始环补回。全量旁路、原谱定期新增抽样、超载有界降级分别记账。即使粗筛和确认使用不同背景，整件阈值仍要联合校准，固定报告规则和最终报警含义。

## 数据和严格划分

| 数据 | 来源和用途 | 可用性边界 |
|---|---|---|
| 现场传送带 | 光电门/编码器和 GPIO；光照/速度/曝光的跨天记录；几何与材料都标注 | 唯一能直接验证此项目缺陷进入成像区到外部报警的路径。采集硬件待确认 |
| HSI-AgriFoodAnomaly | 法国公开传送带 VNIR pushbroom 数据，147 个校准 cube。做组内材料和留出异物族、强背景纹理，优先作为工业条件回放 | 工业模拟条件下的真实线扫，离线校准后的 cube。核对原始扫描次序、采集参数、标注和许可，每一 cube/批次整体划分。 [论文](https://doi.org/10.1038/s41597-026-07835-7) · [数据](https://doi.org/10.57745/QTLG7X) |
| CorkHSI | 实验室扫描器上扫描软木片，SPECIM FX17，224 NIR bands。按原板、类别和批次拆分，测细纹理和小缺陷 | 有真实线扫来源，制成样件 cube。遵循数据与代码各自许可，提前核实非商业条款。 [数据卡](https://huggingface.co/datasets/industoai/CorkHSI) · [论文](https://doi.org/10.1007/978-3-032-31335-5_40) |
| HyperAD Beach / Synthetic / SNP | 先用本地已有数据复现。Beach 为真实无人机线扫，Synthetic 为合成漂移压力，SNP 为多光谱对照 | 三者的异常、背景与工业异物不同，回放不涉及曝光、真实传输或产线触发。 [Zenodo 版本](https://zenodo.org/records/13370800) |
| San Diego、HYDICE、Pavia、ABU | 验证与 PBP、PLP-KRX 和整图方法的基线相容性 | 遥感 cube 的逐行切片可测算术及输入调度。没有真实扫描时序和运营事件，不作工业延迟证据。 [PLP-KRX §3](https://pmc.ncbi.nlm.nih.gov/articles/PMC5579979/) |

按输送批次、日期和样件分 train/validation/test。禁止同一件不同切片进入不同 split。校准投影和阈值用训练/验证集，锁定测试，测试的因果更新只读过去数据。强度、缺陷方向、尺寸 $\{1,2,4,8,16\}$ 行、对比度、缺陷占比、漂移和照明变化构成独立轴，同时注入投影零空间反例与异常突发。为每个像素遮罩保留可映射的事件 ID 和首个有效行。严重不平衡时保留真实缺陷频率，并分列受控高负载。

## 计量与分阶段复现

1. 先锁定 NumPy/SciPy FP64 RX 分数、有效行掩码和逐件定义。用 direct solve 核对 Cholesky，固定正则化和阈值语义，随机排列、病态 SPD、零方差、阈值边界、整数范围和背景切换需专项验证。ERX 的原论文口径按其设定复现，AUC 检测率类指标与 ROC-AUC 区分。
2. 逐行 memmap 回放做三档。无节拍测容量，恒速开环测末端延迟/排队，按相机时间与突发模拟过载。预热与冷启动分开，使用固定生成器、完结计数和实际输入节拍。按 0.5、0.8、0.95、1.05 倍服务容量和 100/500/1000 行/秒采点。验证丢行、乱序与序号缺口；遇丢行/超时仍计入按件漏检。回放延迟以计划发出时刻为起点，另记录实际发出、入队、完成和确认；始终单列软件延迟。
3. 有 CUDA 设备后用同一输出精度跑 C++/SIMD、PyTorch eager、cuBLAS/TRSM、融合 kernel 与 Graph。逐步剥离分配/转置/H2D/同步，复用 pinned slots。Nsight Systems 用于阶段时间线，Nsight Compute 用于少量诊断轮，主数据用低扰动测量。Linux perf 记录 cycles、IPC、cache misses 和内存控制器计数（有权限时）；多核 CPU utilization 以核数归一，GPU 记录占用、利用率、PCIe 吞吐和显存流量。区分 profiler 实测与字节模型。
4. 做接入 LED、光电门、编码器、外部 GPIO/PLC 的现场实验。外部计时同一时钟，跨主机/设备做校准。按触发冷启动、工艺切换、报警风暴和多相机负载分层，分别测 CPU/GPU。如果已经确认采集板支持 DMA/E 及快照切换，再做 FPGA。报告图像丢失与降级比例、缓冲水位及截止前完成率。
5. 每配置至少 5 次独立运行，软件每次至少万行，P99.9 视样本量报告，事件按批次 bootstrap 置信区间。逐配置记录 Git SHA/工作区状态、编译器和驱动、CPU/GPU/FPGA 配置、频率温度、数据校验和、校准版本、split、seed、运行顺序、命令和计时边界。区分 thermal steady state、数据集缓存和冷页。
6. 主指标为首个可见到最终正确报警的 P50/P95/P99、延迟–召回曲线 $P(\text{正确报警且 }T\le t)$、每物件大小的首检行数与截止前召回。分开报像素、行、对象的 ROC-AUC、PR-AUC、固定 FPR 召回和每分钟误报警数。漏检不能通过只统计成功件的延迟而被隐藏。另报告行/秒、光谱向量/秒、波段样本/秒、CPU/GPU 利用率、实际 DMA/内存字节、压缩率和传输率、功耗或每处理行能耗。E 计算压缩率含侧信息、候选回发、padding/包头，记录均值及每个滑动窗峰值。测耗电迹线时写清整机/芯片/加速器边界。

## 本地已运行的最小验证

【已验证实验结论】run_id `rx-cpu-synthetic-20261120`，2026-11-20 CST。Git 基点 `dc33a2de9ff803e457857993bcdb892166001e1f`，原项目有既有工作区修改，基准是独立 C++ 文件。源文件 SHA-256 `b310287d9b3462463b58606813c1620f0a888d205679f1e79e63451af231a41d`。Fedora 45、GCC 16.2.1、Ryzen 7 7800X3D 绑逻辑 CPU 4。PCI 枚举到 RTX 4060，本次环境没有可用的 NVIDIA 设备节点。未进行 GPU/FPGA 或现场采集。原始一次运行输出在本机临时路径 `/tmp/hyperad-rx-early-exit-20261120.txt`，主要指标保存在下表。

```bash
g++ -std=c++20 -O3 -march=native -ffp-contract=off -Wall -Wextra -Wpedantic \
    -fopt-info-vec-optimized=/tmp/hyperad-rx-vector.txt \
    research/low_latency_hsi/rx_early_exit.cpp -o /tmp/hyperad-rx-early-exit
taskset -c 4 /tmp/hyperad-rx-early-exit
```

上面保留历史命令。当前基准已拆分到 `cpp/`，可从仓库根目录构建同一目标：

```bash
cmake -S . -B build/rx-experiment -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=native
cmake --build build/rx-experiment --target hyperad_tests
taskset -c 4 ./build/rx-experiment/hyperad_tests rx_early_exit_benchmark
```

108 波段 × 640 像素，96 条预生成 BIP FP32 行，密集下三角正定因子已知。每个场景 5 轮、8 行/方法显式预热、轮换方法顺序。白化空间标准高斯，以种子 20261120 在首或末分量注入 18 个标准差的偏移。阈值采用平方分数 160。每种方法输出同一格式的二值数组，计时覆盖输出全行数组的评分过程。逐像素参照和提前退出使用同一前代顺序，提前退出每 8 个分量检查一次。SIMD 版本跨 16 个像素求解，GCC 优化报告确认若干内层块使用 64 字节向量。计时后消费输出，避免死代码消除。给定该构造，四场景合计 245,760 像素，提前版与 SIMD 版相对于完整逐像素参照均 **0 判定差异**。

| 注入率与白化分量 | 模式 | P50 µs/行 | P95 | P99 | 行/s | 光谱向量/s |
|---|---|---:|---:|---:|---:|---:|
| 0.1%，第 1 | 完整逐像素 | 1381.3 | 1434.6 | 1592.5 | 719 | 460240 |
| 同上 | 每八维提前检查 | 1372.4 | 1388.6 | 1499.5 | 727 | 465408 |
| 同上 | 完整 SIMD | 207.0 | 220.0 | 228.9 | 4799 | 3071475 |
| 0.1%，第 108 | 完整逐像素 | 1382.1 | 1521.1 | 1607.7 | 717 | 458883 |
| 同上 | 每八维提前检查 | 1374.6 | 1598.8 | 1604.7 | 719 | 460394 |
| 同上 | 完整 SIMD | 206.6 | 216.8 | 223.3 | 4822 | 3086082 |
| 50%，第 1 | 完整逐像素 | 1381.1 | 1396.5 | 1420.5 | 723 | 462742 |
| 同上 | 每八维提前检查 | 714.0 | 755.7 | 836.3 | 1402 | 897145 |
| 同上 | 完整 SIMD | 206.7 | 220.9 | 238.4 | 4797 | 3070116 |
| 50%，第 108 | 完整逐像素 | 1382.4 | 1411.7 | 1450.4 | 721 | 461399 |
| 同上 | 每八维提前检查 | 1373.8 | 1403.6 | 1426.9 | 726 | 464435 |
| 同上 | 完整 SIMD | 206.5 | 220.1 | 242.2 | 4803 | 3073838 |

0.1% 注入时，前/末两种位置分别平均处理 107.889/107.999 个分量，早退 86/19 次（含背景噪声越界）。50% 在首分量时平均处理 58.066 个分量，逐像素 P50 降约 48%。50% 在末分量时仍为 107.999 个分量。四场景最快都是完整 SIMD。吞吐是计时服务时间倒数，scalar 一词指逐像素组织，GCC 仍可优化其内部循环。当前表仅支持 H1 的功能一致性和受控工况下的评分服务时间结论。当前提前退出实现还需在真实光谱上验证；在线背景版的比较、传输、首报警、CPU 带宽、功耗及物理延迟按上述计划独立测量。百分位来自单次进程、480 个样本/配置，跨次/跨平台结论暂缺。

## Beach 上的单次 ERX 回放

【已验证实验结论】run_id `beach-erx-20261120`，2026-11-20 CST。同上 Git 与 CPU 环境，Python 3.15.2、NumPy 2.5.4、SciPy 1.18.1、scikit-learn 1.9.1，OpenBLAS/OMP 单线程。本地 Beach 数据来源为已列的 Zenodo 数据集，图 SHA-256 `af3c948c6e284906b3ccf80d4dc73829c002fa31e60d068a68ef874cadeab731`，罩 SHA-256 `32ee97eae291917fb4cc0cec84962918a33db4c18d86eb7d5e143dfff6f53c56`。核验形状对应，原次序逐行回放，排除前 98 条无输出行，无训练阈值或数据调参。用 5 维 SRP、EMA 0.1、行内分数标准化，1,344,248 个有效像素中 22,593 阳性。单随机种子 ROC-AUC **0.9341**，PR 的 Average Precision **0.1594**。ERX `forward` 的 P50/P95/P99 为 **409/602/752 μs/行**，平均服务时间对应 **2259 行/s**。数据来自 ndarray memmap，可能触发首次访问内存或页的开销，同主机还在做相容性验证。这个时间只围住方法调用，包含其投影、背景更新和行分数计算。ERX 使用低维统计，本节的速度与上面合成全维 C++ 数字对应不同任务。Beach 是航拍背景，AP 和速度均不能替代工业未知缺陷、固定 FPR、端到端报警和多随机种子验证。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 4 .venv/bin/python - <<'PY'
import numpy as np
from time import perf_counter_ns
from sklearn.metrics import roc_auc_score, average_precision_score
from detectors.erx import ERX

cube = np.load("data/beach_dataset/beach_hsi.npy", mmap_mode="r")
mask = np.load("data/beach_dataset/beach_mask.npy", mmap_mode="r")
assert cube.shape[:2] == mask.shape
np.random.seed(20261120)
model = ERX(cube.shape[2], cube.shape[0], buffer_len=99, n_projdims=5,
            momentum=0.1, normalise_md=True)
scores = np.empty((cube.shape[1] - 98, cube.shape[0]))
times_us = []
for i in range(cube.shape[1]):
    line = cube[:, i, :]
    start = perf_counter_ns()
    score = model.forward(line)
    elapsed = (perf_counter_ns() - start) / 1000
    if score is not None:
        scores[i - 98] = score
        times_us.append(elapsed)
truth = np.asarray(mask[:, 98:].T).ravel()
values = scores.ravel()
assert len(truth) == len(values) and np.isfinite(values).all()
print(np.percentile(times_us, [50, 95, 99]), 1e6 / np.mean(times_us))
print(roc_auc_score(truth, values), average_precision_score(truth, values))
PY
```

既有 HyperAD 兼容性检查 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/hyperad-mpl .venv/bin/python -m unittest discover -s tests -q` 通过 7 项。

独立用 `clang++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -fsanitize=undefined -fsanitize-trap=undefined` 编译同一 C++ 源码，四场景均完成，判定差异仍为 0。该构建用于正确性检查。
