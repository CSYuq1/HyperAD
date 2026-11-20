# 公开实现与关键代码路径

核查边界为本地 Git 快照、公开 GitHub 内容与作者论文。源码可读性、许可证、构建、标准一致性与实时性能分别判断。这里引用的未运行实现不计作本地复现。

## WiseGamgee/HyperAD · ERX 和逐行 RX

【源码核查】读取 Git 基点 `dc33a2de9ff803e457857993bcdb892166001e1f` 的 README、Apache-2.0 LICENSE、依赖清单、detectors 和模拟器，并同现有工作区核对关键路径。上游是 Python + NumPy/SciPy/scikit-learn/Numba；未在该快照见 CUDA 或 FPGA 版本。官方提供速度、检测、投影、momentum 实验和阈值搜索，属于实验脚本。已跟踪快照未见独立单元测试目录，当前工作区另有 `tests/test_compatibility.py`、`pyproject.toml` 和 `uv.lock`。已核对的上游基点提交于 2025-02，不能据此推断将来维护状态。复现原论文，先记录本地和上游不同的 Python/数值库及线程；原 requirements 采用较旧的依赖版本。 [仓库](https://github.com/WiseGamgee/HyperAD/tree/dc33a2de9ff803e457857993bcdb892166001e1f) · [数据](https://zenodo.org/records/13370800)

| 关键文件 | 数据路径、分配、稳定性 | 逐行改造要点 |
|---|---|---|
| `erx.py` L44–109 | SRP、行均值/协方差、EMA、加对角项、Cholesky、批量范数。行级状态与论文相符。算两次对角加载，`np.linalg.solve` 为通用求解，初始化与 reset 重建未固定种子的投影；`z`、`delta`、Cholesky/解的工作区均有分配或复制机会 | 增量统计，预分配，triangular solve/TRSM；先保留原公式做对照，重构为快照/固定阈值后再试逐像素或前缀评分 |
| `rx_baseline.py` L48–85 | `np.array(deque)` 每行重建窗口；索引 dropout 会再复制；显式 `inv` 后 `cdist`；因此基准的主要成本可能在重建/统计，并含当前行 | 真正全图 RX 单独实现作为离线参照。对历史窗口保存加/减统计并监测消减误差；发布 SPD 因子。存量代码中，若启用 `bands_dropout`，拟合列子集和打分全列可能维度不匹配，先专项核验 |
| `rx_bil.py` L40–99 | 累加非中心化相关矩阵的逆，`inv(I+x@a)` 的维度为保留训练像素数。缓冲弹出旧行并未在活动递推中做 inverse downdate。首行显式求逆需要充分秩，默认 `pixel_dropout=None` 的算术也需按配置验证 | 若宽度大，比较按区间维护小 $d$ 矩阵与直接 Cholesky。区分累计背景和滑窗；原始实现的慢速不能代表优化后的 RX-BIL 下界 |
| `rt_ck_rxd.py`、`cdlss_ad.py`、`lbl_ad.py` | RT-CK-RXD 缓存初始化且按像素逆协方差更新；CD-LSS 缓存行及行相关，用 Cholesky 范数；LBL-AD 活动路径有 PCA 迭代与投影后求逆，分解精度与正交性需对 SVD/QR 参照验证 | 不把 RT-CK-RXD 缩写当成通用核 RX。按各自论文核对窗口、用的是 correlation/covariance、均值及目标行偏移。初始背景未满时明确有效评估掩码 |
| `utils/simulation_core.py` L42–125，`test_detection/*`，`1_real_time_example.py` | `array.take` 拷贝一条线，计时在采样后、写结果前，仅围住 `forward`；构造全图结果数组。反向路径的索引按 `-idx` 得到 $0,N-1,\ldots,1$；评估的掩码 flip 则是 $N-1,\ldots,0$，直接搭配存在行对齐风险 | 先用人工行 ID 验证反向、线偏移和尾部状态。预映射 cube 并生成行视图，生产者按开放节拍写入预分配环；仿真结果写盘独立计时 |

[ERX 源码](https://github.com/WiseGamgee/HyperAD/blob/dc33a2de9ff803e457857993bcdb892166001e1f/detectors/erx.py) · [其他 detectors](https://github.com/WiseGamgee/HyperAD/tree/dc33a2de9ff803e457857993bcdb892166001e1f/detectors) · [仿真器源码](https://github.com/WiseGamgee/HyperAD/blob/dc33a2de9ff803e457857993bcdb892166001e1f/utils/simulation_core.py)

## Kevin-Caldwell/hyperC · CCSDS 123 C 原型

【源码核查】README 标题使用 hyperCube，组织语境为 FINCH/UTAT。实际仓库 `Kevin-Caldwell/hyperC`，搜索同时找到镜像类项目，核查以该仓库为准。GitHub 仍公开且未归档，成熟度看源码。README 称 open source，但本次访问的 LICENSE 路径未返回许可证，也未能确认明确授权文本。不能仅从 “open source” 推断复用许可。CMake 为三条可执行路径，主机分支写死 `gcc-12`，另有 ARM32 编译设置。读到了 C 源码、构建与文件测试入口，本次未在 Fedora 构建或运行。 [仓库](https://github.com/Kevin-Caldwell/hyperC) · [CMake](https://github.com/Kevin-Caldwell/hyperC/blob/main/CMakeLists.txt)

- `src/predictor.c` 中 `RunPredictor` 按波段、行、列循环，从输入文件对象按邻域取样，更新自适应整数权重并写入结果图。能见到标准相关的局部差分、预测、量化索引与权重递推。波段优先、整图对象和逐样本文件读写接口未提供真实按行采集并发。
- `main/compressor.c` 有 predict/encode/compress 与分阶段测试入口，`main/decompressor.c` 入口走 `TestReconstructor` 或 `TestDecoder`。这不足以证明对所有 CCSDS B-2 码流配置互通。README 也标明解压尚未完整实现。无 RX 矩阵代码。生产前用独立黄金向量测 bit-exact、近无损界、BIL 和端点复位。要做逐行实时需改动 I/O 接口、组织预测状态、复查编码/解码顺序。 [预测器](https://github.com/Kevin-Caldwell/hyperC/blob/main/src/predictor.c) · [压缩入口](https://github.com/Kevin-Caldwell/hyperC/blob/main/main/compressor.c) · [解压入口](https://github.com/Kevin-Caldwell/hyperC/blob/main/main/decompressor.c)

## NTNU-SmallSat-Lab/ccsds123_issue_2_verification_model · 验证参考

【源码核查】WHISPERS 2024 的 Python 高级验证模型。README 声明 MIT，顶层 `LICENSE` 路径本次未返回内容。读取 `ccsds123_i2_hlm/ccsds123.py`，入口读取整幅原始数据、转换为 int64（整图分配和转换）、BSQ reshape 后用 transpose 交换视图、整图预测，按 header 选择 sample-adaptive、hybrid 或 block-adaptive encoder，保存比特流和大批中间 CSV。整数参考适合作为测试向量和编解码追溯基准。依赖以 Python requirements 安装，代码提供阶段计时和论文验证路径，未见面向相机接口的按行服务基准。用 CNES 的实现或已验证编解码器当工程对照，标准一致性以官方测试向量和独立码流对比核验。 [仓库与许可声明](https://github.com/NTNU-SmallSat-Lab/ccsds123_issue_2_verification_model) · [关键实现](https://github.com/NTNU-SmallSat-Lab/ccsds123_issue_2_verification_model/blob/main/ccsds123_i2_hlm/ccsds123.py) · [CNES 对照实现](https://www.connectbycnes.fr/en/ccsds-1230-b-2-ccsds-1210-b-3)

## CorkHSI 和 HSI-AgriFoodAnomaly · 工业条件回放

- **CorkHSI**。本地快照 `9c5901f`，2026-09-12，LICENSE 为 CC BY-NC 4.0，依赖通过 pyproject/Poetry 管理，Python/PyTorch/MONAI 使用 CPU 或 GPU。按 `dataset.py::HSIDataset.__getitem__` 载入整件 raw、dark、white 和 mask，校准/可选谱平均和 padding。评估器建立 3D UNETR（卷积和 ViT）并按完整样件推理，随后将分数、绘图数据搬到 CPU。可见代码符合基于重建误差打分的描述。未完整阅读论文实验部分，准确性需用发布权重与数据复现。损失里矩阵算法不是主路径，Mahalanobis 辅助评分应与 SPD 参照核对。仓库有 tests，未运行其整数据。可复用原数据和掩码做逐行 RX。若迁移 3D UNETR 需设计因果窗口并重训/校验，等待和比较目标都会变化。 [仓库](https://github.com/industoai/CorkHSI-Hyperspectral-Anomaly-Detection-in-Corks) · [数据卡](https://huggingface.co/datasets/industoai/CorkHSI)
- **HSI-AgriFoodAnomaly**。读取了 README、GPLv3 LICENSE、YAML、`dataset/dataloader.py`。基线依赖 Python/PyTorch，`__getitem__` 每项重新加载形状并打开 patch memmap、经 `torch.tensor` 复制到张量。配置含实验室绝对路径，patch 常需 100 或更多行。该版本是 patch CNN 研究对照，没有可见的逐行 RX、CUDA kernel 或 FPGA 数据路径。验证材料未知留出时复用其 cube、分批标注和明确 BIL stride，跳过离线 patch 读取作为热路径。本次未运行整数据及维护/基准的动态验证。 [仓库](https://github.com/lsllabisen/HSI-AgriFoodAnomaly-Dataset) · [读取代码](https://github.com/lsllabisen/HSI-AgriFoodAnomaly-Dataset/blob/main/dataset/dataloader.py) · [论文](https://doi.org/10.1038/s41597-026-07835-7)

## nicyyyy/CS-TTD · 压缩域已知目标签名

【源码核查】作者仓库的 README 将 CS-TTD 与 RDP 两篇论文并列引用。已读 `model.py`、`test.py`、`utils.py`。Python/PyTorch 源码和权重目录可见，未发现独立依赖锁、LICENSE 或 CI。测试脚本从 MAT 载入预先形成的压缩数据及 GT，`RDP_process` 另从目标先验签名估计参数。Transformer 和 CombineCov 网络对展平的全景谱向量评分，`np.float32` 转换、`torch.tensor`、H2D 和结果 D2H 都有实际数据移动。训练读 GT 来取目标/背景，不能直接用作未知异常评估。测试中 `time.time()` 只包前向调用，无 GPU 显式完成同步，后续才复制到 CPU。该数字不能作为完成时刻或报警延迟。RDP 相关先验辅助函数可读，未能确认独立 RDP 论文中的 KL 估计器完整可执行入口。要流化 CS-TTD 需实际的压缩输入与先验生成、固定输入批量、流水时间和 CUDA 同步边界。本次未运行权重。 [仓库](https://github.com/nicyyyy/CS-TTD) · [测试](https://github.com/nicyyyy/CS-TTD/blob/master/test.py) · [数据及先验](https://github.com/nicyyyy/CS-TTD/blob/master/utils.py)

## 源码访问范围

- **HADeLoC/HW-LbL-FAD**。阅读论文中的算法、FSM、HLS 模块和资源表，未找到作者发布的可直接构建 HLS/RTL 工程。目录、许可证、编译、测试、复制等不能从论文推断。可用公开算法重实现，但应记录固定点、质量停止和 FIFO 细节差异。 [HADeLoC](https://doi.org/10.1007/s11554-025-01692-0) · [HW-LbL-FAD](https://doi.org/10.1109/JSTARS.2022.3157740)
- **UAS Spacecube**。论文引文 [42] 给分支 `aerial-rx-paper-release` 和 GPLv3-or-later，网页与 GitHub API 未返回源码；用论文的实现章节为证据。任一 404 都可能是权限、迁移或当前索引差异，无法推断内部实现质量和维护状态。 [论文引文](https://arxiv.org/html/2602.13509v1#bib.bib42) · [作者链接](https://github.com/JacobsSensorLab/spacecube-paper-release/tree/aerial-rx-paper-release)
- **PBSF/PBP、Molero 并行 RX**。已核对发表入口和论文自身能读到的实现说明。此次未定位到对应论文可复现的作者代码提交，不能把同名 MATLAB/Python RX 仓库当官方实现。作者组 fastRX 属于另一条非线性 RX 工作线，站点未能取得内容用于源码审计。 [PBSF](https://doi.org/10.1109/TGRS.2022.3186612) · [PBP](https://doi.org/10.1109/JSTARS.2015.2415782) · [Molero 等](https://doi.org/10.1109/JSTARS.2014.2328614) · [fastRX 代码入口](https://isp.uv.es/code/fastrx.html)
