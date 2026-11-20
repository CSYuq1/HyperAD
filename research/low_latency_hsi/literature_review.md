# 工业高光谱线扫的低延迟异常检测

范围截至 2026 年 11 月 20 日。以 IEEE、Springer、arXiv、作者所在机构存档、官方标准及 GitHub 源码为主，辅以面向 Google Scholar、Semantic Scholar 的题名和引文检索。部分论文只能取得摘要或作者公开段落，逐篇标在[论文矩阵](paper_matrix.md)。检索覆盖 TGRS、JSTARS、JRTIP、ICPR 和 USENIX 等直接先例，也检索了 TIP、TC、TPDS、TCSVT 和 CVF 体系的邻近工作。这里的文献是可核验的研究起点，无法据此断言检索穷尽或某项方法首次出现。

【文献原文事实】ERX 原称 **Exponentially moving RX**。2025 年正式发表于 IEEE TGRS。题名线索 “Progressive Band Processing for Hyperspectral Anomaly Detection” 对应的直接先例是 2015 JSTARS 的 *Progressive Band Processing of Anomaly Detection in Hyperspectral Imagery*，2022 TGRS 另有 *Progressive Band Subset Fusion for Hyperspectral Anomaly Detection*。HADeLoC 是 2025 JRTIP 的压缩与异常检测共执行架构。三者处理的决策依赖、输入粒度和计时边界不同。 [ERX §III–IV](https://arxiv.org/html/2408.14947v2) · [PBP](https://doi.org/10.1109/JSTARS.2015.2415782) · [PBSF](https://doi.org/10.1109/TGRS.2022.3186612) · [HADeLoC §2–4](https://doi.org/10.1007/s11554-025-01692-0)

## 1. 流式 RX 的依赖边界

【严格推导】给定像素光谱 $x\in\mathbb{R}^d$、固定背景均值 $\mu$ 与正定协方差 $\Sigma$，平方 RX 分数为 $(x-\mu)^T\Sigma^{-1}(x-\mu)$。逐像素打分只需要该像素和之前发布的背景。全图 RX 的等待来自用整景估计背景。中心局部 RX 的等待来自目标之后的空间邻域。仅历史窗口可通过统计量随像素或行到达更新，保持因果性。对中心窗口，若需之后 $h$ 行，最早输出至少再等 $h/f_\text{line}$。历史窗口在初始化后可以持续输出当前行。

【文献原文事实】CD-LSS 的 Cholesky 分解与因果窗口、RX-BIL 的按行矩阵递推、递归 KRX 的核窗口已有多年先例。HyperAD ERX 的路径是稀疏随机投影、当前行统计、EMA 更新、Cholesky 打分。当前行先进入背景，故输出依赖完整行。在同一行后处理启用标准化时，还要汇总全部分数。ERX 实际无需保存 99 行原始光谱，`buffer_len` 是预热门限。上一版本背景立即打分可去掉行统计屏障，需作为新的变体验证阈值及质量。 [ERX §III](https://arxiv.org/html/2408.14947v2) · [CD-LSS](https://doi.org/10.1109/JSTARS.2017.2725382) · [PLP-KRX §2](https://pmc.ncbi.nlm.nih.gov/articles/PMC5579979/) · [HyperAD ERX 代码](https://github.com/WiseGamgee/HyperAD/blob/dc33a2de9ff803e457857993bcdb892166001e1f/detectors/erx.py)

## 2. Cholesky 提前判定与序贯检验

【严格推导】固定背景快照、波段排列、阈值 $\tau$ 和规则 $S_d>\tau$。令 $\Sigma=LL^T$，$Lz=x-\mu$。第 $i$ 个分量为

$$
z_i=\frac{x_i-\mu_i-\sum_{j<i}L_{ij}z_j}{L_{ii}},
\qquad S_k=\sum_{i=1}^k z_i^2\le S_d.
$$

任意 $S_k>\tau$ 可提前输出完整 RX 对应的异常标签。前 $k$ 个原始波段齐备时，所需因子就是前导主子矩阵的 Cholesky 因子。任意置换 $P$ 后须重新分解 $P\Sigma P^T$ 并同步置换均值和输入。完整分数在实数算术下不变，过阈分量数一般会变。任意到达的已知波段集合 $J$ 也有下界 $r_J^T\Sigma_{JJ}^{-1}r_J$，其中 $r=x-\mu$。剩余增量是以 Schur 补为协方差的条件残差能量。动态改变集合可以用增量分解，或预先限定少量可验证的波段顺序。逐点重分解的开销可能超过收益。

【严格推导】无界剩余光谱允许任一未观察波段产生任意大的条件残差，所以仅凭 $S_k\le\tau$ 无法提前保证正常。若原始残差有硬区间，可把已知前缀贡献写入尾部条件均值，用三角区间传播取得 $|z_i|\le M_i$；当 $S_k+\sum_{i>k}M_i^2\le\tau$ 时可严格提前判正常。界必须覆盖定标、饱和、坏点替换和数值误差，逐分量区间可能过宽。阈值浮点实现需要固定同一算术路径或验证误差界，在边界区回退到参照实现。正则化、阈值、整行归一化或背景版本发生变化时，需要重新证明与目标基线等价。若应用需要精确热图，提前给报警后仍需补算完整分数。

【文献原文事实】PBP 按 BSQ 波段推进异常检测。PBSF 在接收波段后逐步融合波段子集并在部分场景用检测结果判断何时停止。其融合表示与判定流程未给出“与固定全波段 RX 逐样本二值判定等价”的证书。Wald SPRT 用似然比与两条边界在模型假设下约束错误。使用拟合正常分布与预设异常备择时，可以降低平均观察波段数。未知缺陷没有统一的已知备择分布，训练数据上得到的 early exit 概率也不保证材料、光照漂移后的风险。若用 $\chi^2$ 尾部近似，已知高斯背景和固定协方差下才有简单推导，经验估计、筛选和持续多次查看应重新校准。可用按时间并集校正、预设 alpha spending 或合法 e-process 处理重复检验。按行与按件的误报也要分开。 [PBP](https://doi.org/10.1109/JSTARS.2015.2415782) · [PBSF §V–VI](https://yuleiwang1.github.io/files/Progressive_Band_Subset_Fusion_for_Hyperspectral_Anomaly_Detection.pdf) · [Wald 1945](https://doi.org/10.1214/aoms/1177731118) · [Howard 等 2021](https://doi.org/10.1214/20-AOS1991)

【AI 推断】实现上将告警时刻与服务完成分开。CPU 可每 4–16 分量检查，SIMD 按活跃 lane 掩码并在整组满足条件时停止。GPU 可先做固定前缀、发出已确认异常并仅对未完成像素启动后续计算。异常稀少时大多数 lane 仍要完整求解，compaction、追加 kernel、稀疏写出与早发告警路径须独立计时。波段顺序应最小化按物理可用时间加权的首个可靠越界时刻，背景方差排序或已知缺陷排序只适合作对照。

## 3. 压缩和检测的联合设计

| 路径 | 链路发送内容 | 可直接运行的检测 | 边界与代价 |
|---|---|---|---|
| CCSDS 123.0-B-2 / JPEG-LS | 可变长预测残差码流 | 通常先按编码状态解码，相同预测残差也可定义新的 detector | 无损恢复样本可复用原判定。近无损误差经白化可能被放大。定长/可切片、小块与更大上下文的码率、随机存取和最坏延迟不同 |
| 直接 PCA、SRP 或波段子集 | 定长投影/子光谱 | 在投影背景上直接 RX | 减少传输的前提是投影位于瓶颈前。投影后估计背景、重定阈值并记录量化与元数据 |
| 背景子空间残差 | 子空间坐标加一个或多个残差能量/谱组统计 | 残差阈值或 RX 子评分 | 能量特征可保留方向未知的异常强度，也会对读噪和漂移敏感。需在原始光谱仍可访问的位置计算 |
| HADeLoC | 压缩表示与检测输出 | FPGA 上共享运算，分别输出压缩及残差检测结果 | 有分块与背景学习；可检验共享算术的硬件复用收益 |
| 重建无关压缩目标检测 | 光学或数值压缩测量 | 已知签名库或特定分布建模的 HTD | 目标签名与受限分布的保证需要单独验证能否迁移到开放集异常 |

【文献原文事实】CCSDS 123.0-B-2 Blue Book（2019 年原版，官方目录的合订版包含截至 2021 年 2 月的勘误）定义多/高光谱样本的预测、误差受限量化、熵编码及比特流格式。与 JPEG-LS 的局部上下文预测和 Golomb 类编码相比，CCSDS 123 在标准内直接描述跨谱自适应预测的方式及多种熵编码。不同 sample order、coder 和端点策略对应不同延迟，尤其要检查 hybrid 码流反向解码路径。HADeLoC 共享参考像素提取和投影，中间结果用于适配压缩与背景子空间残差检测。Krishnamurthy、Raginsky 和 Willett 的 ICASSP 2010 工作对已知候选签名、彩色高斯背景下的压缩目标检测建立理论。2024 TGRS 的 RDP 论文在特定谱统计假设下构建压缩域分布和 KL 方法。 [标准 §4–5](https://ccsds.org/wp-content/uploads/gravity_forms/5-448e85c647331d9cbaf66c096458bdd5/2025/01/123x0b2e2c3.pdf) · [ITU T.87](https://www.itu.int/ITU-T/recommendations/rec.aspx?lang=en&rec=4395) · [HADeLoC §2.3](https://link.springer.com/article/10.1007/s11554-025-01692-0) · [ICASSP 2010 原文](https://maxim.ece.illinois.edu/pubs/krishnamurthy_raginsky_willett_ICIP10.pdf) · [RDP](https://doi.org/10.1109/TGRS.2024.3392847)

【严格推导】令发送特征 $y=Ar$，满行秩 $A$ 的低维 RX 为 $y^T(A\Sigma A^T)^{-1}y$，等于白化向量在 $A\Sigma^{1/2}$ 行空间中的投影能量。该值不超过全维分数，且存在 $Av=0$ 的任意幅值异常 $v$。投影在有限点集上近似保距离的结论不能消除这个反例。全维可逆旋转同时变换均值和协方差时 RX 不变。PCA 只保留大特征值方向时舍弃的恰可能是高白化显著性的低方差方向，例 $\Sigma=\operatorname{diag}(100,0.01)$、$r=(0,1)^T$ 给出全维分数 100，而 PCA 第一分量为 0。可用小主投影、低方差补充通道、分谱组残差与全光谱抽检的混合表示压低实际漏检风险。若量化误差在白化空间满足 $\|L^{-1}e\|\le\epsilon$，解码分数 $\hat S$ 对应的全维区间为 $[\max(0,\sqrt{\hat S}-\epsilon)^2,(\sqrt{\hat S}+\epsilon)^2]$。区间落在阈值一侧时可出证书，边界像素需更多精度。

## 4. 波段与采集

【文献原文事实】Specim FX17 的 MROI 可减少实际读出波段。厂商给出的上限依型号、接口、ROI 和曝光而变。带光栅的常规推扫将空间横向与波长色散到阵列两个轴，同一次曝光形成一行的多波段信号。ADC、传感器读出、相机 FPGA 打包、SDK 回调可以具有不同可用时序。实验前用厂商 SDK 与逻辑时间戳确认 ROI 是跳过 ADC/读出、固件裁剪或主机过滤，以及配置生效的行号。液晶光谱复用等专用硬件可产生压缩测量，但其掩模切换和曝光会增加时间预算。 [Specim FX17 MROI](https://www.specim.com/specim-fx17-state-of-the-art-in-industrial-hyperspectral-imaging/) · [CS-MUSI](https://pmc.ncbi.nlm.nih.gov/articles/PMC8320867/)

【AI 推断】固定 MROI 适合先做慢速配置切换或针对已知工艺材料族做离线选择。动态选择若依赖当前行的初步输出，须具备行内读出控制、原始缓冲回读或第二狭缝；换 ROI 再扫下一行观察的是移动后的对象区域。普通相机若整行回调才交付，波段提前退出先省计算。相机 FPGA 先裁剪可省链路和主机内存，只有传感器层跳读并处于读出瓶颈时才可能缩短物理采样周期。

## 5. 协方差与背景更新

【严格推导】在线中心化统计可保存样本数、均值和二阶中心矩阵。合并两组时 $M_{2,a+b}=M_{2,a}+M_{2,b}+(n_a n_b/(n_a+n_b))(\mu_b-\mu_a)(\mu_b-\mu_a)^T$。以权重 $\alpha$ 合并两个分布的总体协方差时，相应项为 $\alpha(1-\alpha)\Delta\mu\Delta\mu^T$。ERX 对行内协方差直接做 EMA，与这一统计目标不同。在线方法先明确要估计行内散布还是跨行背景混合，再据此决定是否加入跨均值项。对从静止到污染比例升高的背景需记录分数随缺陷运行长度衰减的速度。

对 $A+uv^T$，Sherman–Morrison 的逆增量为 $-A^{-1}uv^TA^{-1}/(1+v^TA^{-1}u)$，分母必须远离零。Woodbury 的 rank-$r$ 更新解 $r\times r$ 系统，若令 $r$ 等于 640 个像素，收益很容易反转。Cholesky rank-one update 代价 $O(d^2)$，downdate 必须保持 SPD，且缩放背景后固定对角正则项相当于额外加载，不应直接当作单次 rank-one。比较 SYRK 加重新分解、平方根递推和低秩子空间加噪声地板。短窗口、坏波段和低方差通道应测试 shrinkage 或对角加载，维护条件数和 $\|LL^T-\Sigma\|$，周期性重算与回退。 [CD-LSS](https://doi.org/10.1109/JSTARS.2017.2725382) · [ERX §III](https://arxiv.org/html/2408.14947v2) · [LAPACK DPOTRF](https://netlib.org/lapack/explore-html/d2/d09/group__potrf_ga84e90859b02139934b166e579dd211d4.html)

【研究假设】以上一有效快照判定，异步更新工作者维护每条线独立版本和年龄，抑制当前样本自污染和更新屏障。固定节拍、按漂移触发、限制更新预算与异常门控各自可能降低背景质量或造成滞后。门控过强会把新正常材料长期挡在背景之外，因此要测工艺切换后的恢复行数、污染期间的召回率及正常误报。

## 6–8. 硬件、内存、光学

CPU、GPU、FPGA 的比较以及光学与读出下界见[瓶颈分析](bottleneck_analysis.md)，可执行的 A–E 基线见[实验计划](experiment_plan.md)。优先量化相机、主机和算法各能提供的最早数据粒度。Molero 的 CUDA/CPU RX 给出整图并行参考，HADeLoC 给出端侧流水参考，2026 UAS 系统提供现场端到端定义，2026 工业分选提供实际系统对照。评估应包括强逐行基线与按件尾延迟。 [Molero 等](https://doi.org/10.1109/JSTARS.2014.2328614) · [HADeLoC](https://doi.org/10.1007/s11554-025-01692-0) · [UAS §5–6](https://arxiv.org/html/2602.13509v1) · [工业分选](https://doi.org/10.1016/j.rineng.2026.110030)

【已验证实验结论】本地 C++ 实验的范围为已到内存的一行光谱、固定背景和平方 RX 阈值，完整结果和复现命令见[实验计划](experiment_plan.md)。研究假设的可行性与反例见[研究机会](research_opportunities.md)。
