# 高光谱线扫异常检测的延迟测量与归因计划

主指标为**一个缺陷首次进入有效成像区域，到第一条匹配该缺陷的可靠报警在约定输出端可见**的时间。先选定报警输出端，例如 GPIO 沿、PLC 输入沿或明确的下游消息消费点。每次比较固定检测工作点、线频、输入、背景更新语义、输出规则和丢行策略。同步报告截止前召回率、误报率和吞吐。

当前 HyperAD 可测三项软件量。`forward` 是检测器调用时间，`start_lag` 是当前输入从计划到达到开始读取的等待，`line_to_score` 是**被评分的那一行**从计划到达到分数就绪的时间。已有回放结果保存在各轮的 `latency_results.csv`。早期只留均值的 RX Baseline 归档可作吞吐对照，无法补算分位数。 [逐行计时源码](../../test_speed/run_speed_test.py) · [结果汇总代码](../../test_speed/show_speed_results.py) · [系统瓶颈背景](bottleneck_analysis.md)

## 阶段表

每个时间戳必须关联同一次扫描的 `stream_id` 和 `line_id`。流水线按数据依赖建时间线。跨行确认再关联 `object_id` 和用于下决策的各行 ID。部分相机或 SDK 只能暴露合并边界，在表中将对应阶段合并实测并标记分段不可见。

| 阶段 | 可能的延迟来源 | 怎么测 | 归因对照 |
|---|---|---|---|
| 1. 进入视野至首个有用触发 | 缺陷前缘刚错过触发，光电门安装偏移，编码器/触发相位，移动速度变化 | 将光电门、编码器和相机触发都接到同一逻辑分析仪。用几何标定确定狭缝处的进入时刻。重复改变进入相位 | 同一缺陷速度下扫不同相位。若以标签首行代替进入时刻，明确这是代理起点 |
| 2. 曝光与有效信号形成 | 积分时间、运动模糊、占像素面积、信噪比、饱和 | 捕获 camera ExposureActive 或有文档语义的曝光状态输出。同一对象对比不同曝光和照度下首个通过质量阈的行 | 同时测精度，区分曝光结束与首次积累到足够识别证据 |
| 3. 传感器读出和 ADC | 有效波段/像素的读出顺序、ROI/binning、并行接口和内部流水 | 设备 SDK/硬件提供读出边界或首末数据标记时采集。记录首个可用波段和整行末尾的时差 | 公平对比相同曝光条件下全幅、ROI、对应的 SDK 回调。相机内部无可用信号时只报曝光至链路可见合并量 |
| 4. 相机端处理、缓冲及组包 | FPGA 端定标、压缩、FIFO 等行、组包/打包、缓存溢出 | 厂商硬件时间戳、设备流水线计数器、包序号和首末包时间。确认时间戳定义 | 比较 raw/压缩、缓冲深度和包尺寸，记录实际字节率及丢包 |
| 5. 链路与采集 DMA | 链路串行化、NIC/采集卡收包、重传/丢包、PCIe DMA、IRQ 合并 | 有硬件支持时取首末包的硬件 RX 时间戳。采集卡取 DMA 完成事件或驱动 tracepoint，记录 descriptor 和 line ID | GigE 取包、采集卡取 descriptor。按实际接口选。使用已知负载并记录错误计数 |
| 6. 驱动、SDK 到用户态 | 中断/softirq、NAPI、socket 缓冲、驱动到 SDK 的调度、SDK 凑批与隐藏复制 | 驱动完成时间、socket recv 或 SDK 回调首个用户态打点、环形缓冲 publish。用运行队列、IRQ 与系统调用跟踪核对 | 改 SDK 回调粒度/IRQ 策略前后各测一轮。同时观察回调批大小和丢行 |
| 7. 入队、排队与凑批 | 环形队列积压、等待消费者、最大批延迟、反压或 drop、线程唤醒 | 记录每行 publish/consume、队列深度和批次提交时间，保存实际输入速率和 drop 计数。回放用独立到达计划 | 恒速与突发回放、batch=1 和多行、关闭后台负载及受控干扰。把实际队列等待和线程调度事件关联 |
| 8. 读输入和 CPU 拷贝 | `Sampler.get_sample` 中的 `np.take` 行提取、SDK copy、落盘回放缺页、布局转置、数据类型转换、分配 | 从 dequeue 到输入可用打点。额外记录 copy/转换的字节数、stride、dtype 和分配次数。对现有 `Sampler.get_sample` 单独测 | 连续行视图与带跨距布局、预分配与临时分配、常驻内存与冷页，每次只改变一项 |
| 9. 解包、校准、预处理 | 12-bit 解包、白/暗校准、坏波段、归一化、空间重排 | 给每个预处理函数记录起止，在包、ROI 和行标识一致时比较 | 分步和融合版用同输入同精度，报告逻辑字节及实际搬运证据 |
| 10. 降维或波段选择 | dtype 转换、框架校验、稀疏/稠密投影、投影矩阵访存 | 分别测 `transform` 总时间、类型转换、稀疏乘法及输出可见的时间。用 profiler 找实际实现符号 | 同输入比较提前整理布局/类型、sklearn 接口与直接乘法、C++ SIMD。控制投影矩阵和维数 |
| 11. 背景统计与发布 | 行均值、协方差、EMA、整窗重建、正则化、分解、更新与评分共享资源 | 记录统计开始/完成、因子就绪、快照 publish、评分所用版本与 age。异步更新还要记录排队 | 更新先于评分、旧快照评分与纯固定背景三种对照。行内仅计算一次的矩阵可单独算其摊销耗时 |
| 12. H2D、设备输入可用 | pageable staging、pinned 内存影响、提交/复制排队、PCIe/拷贝引擎竞争 | Nsight Systems 捕获 API 和 GPU memcpy 时间线。同流 CUDA events 测设备区间，从 host publish 另记可见到达时间 | pageable/pinned、payload 尺寸、融合拷贝。RDMA 模式用受支持的完成信号和 profiler 对齐 |
| 13. GPU kernel 提交、等待与执行 | dispatcher/launch、stream 依赖、与别的 stream 竞争、访存、低占用、固定开销 | Nsight Systems 分开看 CPU API 时间、设备开始/结束与依赖事件。kernel 本身用 CUDA event/活动记录。Nsight Compute 小样本查算子 | 单 kernel/融合、普通提交/Graph、多/单 stream，报告同质量结果与提交到设备开始的差 |
| 14. CPU/GPU 白化与评分 | 三角求解、SIMD 布局、逐像素分支、阈值比较、前缀退出 | 给 factor/solve/norm/threshold 各打点，输出首个可置信证书和整行完成时刻。记录退出分量数和候选数 | 同背景版本和顺序比较满维、提前判定、批量库求解与显式 SIMD |
| 15. D2H、同步与事件线程 | 整图/分数拷回、`synchronize`、轮询、主机读结果阻塞 | 分开记 D2H start/end、设备结果 ready、host 获得证书、线程被唤醒。用 CUDA API trace 核对同步点 | 只回传事件/回传整行，异步/同步，核对 D2H 与 GPU 计算重叠 |
| 16. 额外空间或跨行证据 | 旧行作为输出目标、观察未来行、跨行聚类、最小面积/连续几行、事件确认与滞回 | 记录目标行 $i$、实际出分调用行 $j$、用于确认的最后一行、首个/最终正常和异常决定 | 比较单行/多行规则，报告未能判定的对象。通过行 ID 和真实触发时间直接测跨行等待 |
| 17. 报警编码与发布 | 队列、日志、消息序列化、系统调用、串口/PLC 周期、网络收发 | 记录开始发布、提交、下游实际收到或 GPIO/PLC 边沿。用同一逻辑分析仪测物理输出 | 日志异步/同步、直接 GPIO/总线/网络。需要执行器指标时，另测 PLC 收到到动作发生 |
| 18. 贯穿全链条的抖动 | 线程被抢占、迁核、锁、系统调用、软中断、缺页、内存压力、频率、过热、后台日志/图形任务 | 应用事件 ID 和单调时钟，加 perf 的 PMU/采样与 eBPF 的调度/内核事件。按慢行时间窗匹配 | 同环境配对运行，改变一个干扰因子。用锁/IRQ 时间线和低扰动重复确认相关性 |

## 时钟与样本关联

- 主机打点用 `CLOCK_MONOTONIC`。本机 CPython 的 `perf_counter_ns()` 对应该时钟。eBPF 初始验证用 bpftrace `nsecs(monotonic)`，并确认 host/TID 与探针看到的 PID namespace 一致。两台设备各自的单调时钟无共同原点。 [bpftrace 0.26 标准库](https://bpftrace.org/docs/release_026/stdlib)
- 相机、NIC PHC、编码器和 CPU 不同域时，优先用共同 GPIO/触发或可验证的 PTP 同步，记录原始时钟、映射和校准误差。多次共同时标可拟合偏移和漂移。GPU 用 CUDA events 或 Nsight Systems 对齐 CPU 与 GPU 时间线。不能直接用设备时钟减 Python 时钟。 [Linux 包时间戳](https://docs.kernel.org/networking/timestamping.html) · [Linux PTP](https://docs.kernel.org/driver-api/ptp.html) · [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- 建议记录 `run_id, stream_id, line_id, scored_line_id, object_id, stage, clock_domain, t_ns, thread_id, model_version, bytes, queue_depth`。高频打点用预分配定长缓冲和批量落盘，另行统计记录溢出。冷启动、预热无输出、超时、错误、丢行和试验结束尚未完成都应标注，避免只统计成功样本。
- 原因与众多候选权重不应只用全局 P99 比较。为最慢 1% 的实际行或对象回看其关键路径，找相同 ID 的中位/正常样本作对照。流水线重叠及跨行等待要通过时间线解释。**各阶段 P99 相加得不到端到端 P99。**

### 当前软件回放的可加分解

当前调用处理第 $j$ 行并返回第 $i$ 行的分数。$A_k$ 是第 $k$ 行的计划到达时刻，$D_j$ 是当前行开始取数据的时刻，$F_j$ 和 $S_j$ 分别是进入 `forward` 与返回分数的时刻。同一条结果可按下式分解。

```text
S_j - A_i = (A_j - A_i) + (D_j - A_j) + (F_j - D_j) + (S_j - F_j)
          = 行偏移等待      + 当前行启动滞后    + 取行/搬运           + forward
```

在固定 500 行/秒时，RX Baseline 的 49 行偏移在每个有效输出上贡献 98 ms。当前脚本直接记录第二项、第四项及总和。第一项可由配置推导，第三项需要打点或在保留逐条对齐且记录误差后，用上式推导残差。对持续过载的运行，输出时间依赖回放长度，必须随负载、丢行政策和队列增长一起报告。

## 分阶段测量计划

| 顺序 | 实验 | 固定对象/变量 | 输出与通过条件 |
|---|---|---|---|
| A. 验证埋点 | 合成小样本，用确定性时钟或插入已知 sleep 的 detector。同一随机种子比较埋点开关 | 当前 ERX、中心 RX 两种语义。固定 0/49 行输出偏移、已知处理时间 | 各区间非负，ID 对齐，总量可重建。确认预热和结束无输出被计数。测埋点开销，对比无探针、仅应用打点、启用 perf、启用 eBPF |
| B. CPU 热路径 | 500 px/行、100/200 bands、先单核单 BLAS 线程。合成内存输入或已缓存的同一线扫 cube，多次预热后无节拍 | 固定 NumPy/SciPy、dtype/布局、背景和阈值。每次切换一个因素。ERX 优先拆取行/投影/协方差/评分，RX Baseline 优先拆整窗重建、均值、协方差、逆和距离 | P50/P95/P99，服务容量、CPU cycles/line、instructions/line、各阶段平均工作量、P99 行时间线 |
| C. 固定线频和突发 | 先试 500 行/秒，再按实测容量选约 50%、80%、95%、105% 的负载点，注入短时突发 | 固定输入顺序、完整队列政策、最大缓冲和观测窗口。当前内存回放是按计划到达的虚拟队列 | 开始滞后/出分 P99、稳定出分率、积压峰值与恢复时间、丢行和截止率。区分服务瓶颈与调度 |
| D. 有标签行回放 | 保留真实采集顺序，光谱和掩码按行对齐。用正常验证段锁定阈值，逐对象留出测试 | 固定误报率与同一对象合并规则，按缺陷尺寸、对比度及缺失行分层 | 首次有标签行至首个正确报警的软件延迟、检测到的对象数、截止前召回曲线。固定线频计算的行起点是物理起点的代理 |
| E. GPU 专项 | 利用同一批主机输入，逐步测 CPU、仅 GPU 算、pinned 传输 + GPU、真正集成的流水线 | 比较 batch=1 与已有批处理，先用同一分数精度和背景。按需覆盖 Graph、融合和同步策略 | CPU API、H2D、kernel、D2H、等待、事件输出时间线。设备侧分解和整体应用基准分开采 |
| F. 现场端到端 | 同一采集仪记录光电门进入狭缝的校准代理、触发、曝光或 DMA 信号（若可用）与报警输出 | 实际工业照明、速度、缺陷及接口。预注册阈值、容许漏检/误报与截止期 | 物理端到端 P50/P95/P99、不同缺陷尺寸的时限召回，以及上一阶段代理指标的偏差 |

每个稳定配置建议先采至少 10,000 条有效行，跨次重复至少 5 次，再根据有效样本量报告 P99/P99.9。按连续行块或对象重采样作置信区间。未命中不能从质量汇总中剔除。正式 P99 以低扰动、关闭重探针的运行作为基准。记录 Git commit、脏状态、命令、设备与驱动、NumPy/SciPy/BLAS、核心/线程亲和性、频率温度、数据哈希、配置和种子。 [A–E 算法与数据计划](experiment_plan.md)

## perf 归因方案

**先测总体计数，再采样定位热点，最后只针对候选瓶颈补事件。** 下列命令从 `test_speed` 运行，使用已激活的 Python 环境。让 `config_path` 指向只启用目标模型的短测配置，`out_dir` 用来放本次 perf 工件。若目标是 RX Baseline，给测速命令加 `--refresh-rx-baseline` 才会实测而不读旧结果。

```bash
config_path=/absolute/path/to/erx-only.yaml
out_dir=$(mktemp -d /tmp/hyperad-perf.XXXXXX)
cmd=(env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 4 python
     run_speed_test.py --config "$config_path")

perf list --details > "$out_dir/events.txt"
perf stat -x ';' -o "$out_dir/work.csv" \
    -e task-clock,cycles:u,instructions:u,context-switches,cpu-migrations,page-faults \
    -- "${cmd[@]}"
perf stat -x ';' -o "$out_dir/cache.csv" \
    -e branches:u,branch-misses:u,cache-references:u,cache-misses:u \
    -- "${cmd[@]}"

perf record -o "$out_dir/erx.data" -e cycles:u -F 99 --call-graph dwarf,8192 \
    -- "${cmd[@]}"
perf report -i "$out_dir/erx.data" --stdio --no-children

# 调用栈采样受限时，先采集用户态平面热点
perf record -o "$out_dir/flat.data" -e cycles:u -F 199 -- "${cmd[@]}"
perf report -i "$out_dir/flat.data" --stdio --no-children --sort dso,symbol
```

| 要回答的问题 | 用什么及怎么看 | 怎样证实 |
|---|---|---|
| 额外时间是 CPU 在算，还是线程在等？ | `task-clock` 与 wall-clock 的比例，加线程切换/迁移/缺页，应用打点给原始区间。多线程的 task-clock 是各线程累计值 | 同时看单线程或每 TID，若排队/阻塞大再进 eBPF。单靠上下文切换计数不能推断阻塞时长 |
| 哪个函数消耗了 CPU？ | `perf record` 和 `perf report --no-children` 查投影、NumPy copy、OpenBLAS、CPython、矩阵求解等符号。用调用栈区分库内部来自哪一层 | 整轮进程含 import、分配、预热和写盘。正式定位使用足够长的稳态热循环或只在稳态开启计数，分开报告 cold start |
| 是算术、分支还是访存？ | 同一范围计算 IPC、branch-miss 比例、cache 事件/line。通用 cache 事件严格按本机 PMU 描述解释 | 数据常驻 vs 缓存冷、BIP/BIL、同 FP32 和同输出、改变退出分支。IPC 或 cache-misses 单项无法证明内存瓶颈 |
| DRAM 带宽和热点地址 | 先按实际 stride/payload 和显式复制建立字节账本。按 `perf list --details` 和 AMD 数据手册核对 Data Fabric 的读/写 beat、域和单位。可用时再测 `perf mem`/IBS | uncore 往往为系统范围。空闲/相同负载两轮做对照并说明归属限制。默认 cache-misses 不作实际 DRAM 带宽 |
| 取不到正确调用栈 | C++ 优化版本使用 `-g -fno-omit-frame-pointer` 可试 `--call-graph fp`。预编译库栈展开不齐时用 DWARF、检查 build-id 与符号 | 测 fp/DWARF 采样扰动。剔除测试工具和符号解析差异之后再比较 |

先检查事件是否为 `<not supported>` 或 `<not counted>`，以及 multiplex 时实际运行比例。若容易 multiplex，拆成多轮小事件组，在相同输入和工作点下重复。对 C++ 部分可用 `perf annotate` 核对 SIMD 指令、循环热点与瓶颈方向。AMD IBS/DF 探针和 scope 以设备和权限验证为准。

调度跟踪有权限时，可用以下命令确认 eBPF 结果中的长等待。运行目标应含固定线频回放，先从几十秒以内的短配置开始。

```bash
perf sched record -o "$out_dir/sched.data" -- "${cmd[@]}" --line-rate 500
perf sched timehist -i "$out_dir/sched.data" -t TARGET_TID
```

关注 wakeup 到上核的调度延迟与下核到再次上核的总间隔，和应用中的计划到达、真实开始读取对齐。如果追踪环境禁止系统调度事件，调用栈和用户态 stage 计时仍可继续。 [perf stat](https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/perf-stat.txt) · [perf record](https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/perf-record.txt) · [perf sched](https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/perf-sched.txt) · [Linux perf 权限](https://docs.kernel.org/admin-guide/perf-security.html)

## eBPF 归因方案

用 eBPF 回答线程为什么在等待。先做低频聚合，找到信号再开短时间细追踪。以服务线程的 Linux TID 为筛选条件，逐个覆盖采集、评分、背景更新和报警线程。多进程、容器及 BLAS worker 需先确认 PID namespace、主进程 ID 和实际 TID。调度 tracepoint 常在另一个线程上下文触发，应按事件载荷的 `args.pid`、`args.next_pid` 或 `args.prev_pid` 筛选。

1. **可运行等待和下核时间。** 关联 `sched_wakeup`/`sched_wakeup_new` 与 `sched_switch`，统计 wakeup 到真正上核。在 `sched_switch` 中记录目标线程下核到再次上核。这第二段包含阻塞与主动休眠、被抢占和 runnable 等待。用事件状态与 `perf sched timehist` 进一步归因。回放脚本为了线频调用的 `sleep` 属于计划等待，只有相对计划到达的超出部分进入 `start_lag`。
2. **锁和阻塞系统调用。** 按目标 TID 跟踪 `raw_syscalls:sys_enter`/`sys_exit`，将入口时间和 syscall ID 存表，出口计算 wall time，按 ID 聚合。优先检查 futex、读/收包、poll/epoll、clock_nanosleep、ioctl 等实际出现的调用。用 `perf trace` 或本机 ABI 映射 syscall ID。调用总时间可以包含调度等待，需与 off-CPU 时间线求交，避免重复计入。用户态锁自旋通常不进入内核，另外看 perf 的热点栈。
3. **缺页、I/O 与驱动。** 先用 perf 的 minor/major faults 作筛查。主机存在相应 tracepoint 时跟踪用户页错误或块设备请求，设备完成事件按 request/descriptor 关联。若有 SDK DMA 完成事件、NIC 接收统计或 IRQ/softirq 事件，按 CPU、队列或设备做短采样，并与包/行序号核对。只能按时间窗口关联的中断属于相关证据，不足以证明它造成某条线的延迟。
4. **定位具体慢行。** 用统一单调时钟记录超过阈值的 probe 起止、TID、CPU，和应用事件 `line_id` 关联。低频 USDT 或 Linux user_events 可给 C++ 采集、取行、投影、等待、报警添加稳定边界。只有在确认符号实际存在时才对 native SDK 或 BLAS 函数挂 uprobe/uretprobe。Python 方法边界优先显式埋点。检查 trace 的丢事件计数与启用探针后的 P99 漂移。 [Linux tracepoints](https://docs.kernel.org/trace/tracepoints.html) · [uprobes](https://docs.kernel.org/trace/uprobetracer.html) · [user_events](https://docs.kernel.org/trace/user_events.html)

### 单线程调度脚本

先在有观测权限的终端确认 tracepoint 及字段。本机已有 bpftrace 0.26，但当前会话在枚举 tracepoint 时报告缺少 `CAP_DAC_READ_SEARCH`。以下属待执行方案。TID 应来自被测 worker，例如用 `ps -L -p TARGET_PID -o pid,tid,comm` 核对。

```bash
bpftrace -lv 'tracepoint:sched:sched_wakeup*'
bpftrace -lv 'tracepoint:sched:sched_switch'
bpftrace -lv 'tracepoint:raw_syscalls:sys_*'
```

以下保存为 `runqueue.bt`，在目标线程存活时传其实际 TID。直方图单位为 µs。下核间隔与 wakeup 后可运行等待可能重叠。

```bpftrace
tracepoint:sched:sched_wakeup,tracepoint:sched:sched_wakeup_new
/args.pid == $1/
{
    $target = args.pid;
    if (!@wake[$target]) {
        @wake[$target] = nsecs(monotonic);
    }
}

tracepoint:sched:sched_switch
/args.prev_pid == $1 || args.next_pid == $1/
{
    $now = nsecs(monotonic);
    if (args.prev_pid == $1) {
        @off[args.prev_pid] = $now;
    }
    if (args.next_pid == $1) {
        $target = args.next_pid;
        if (@wake[$target]) {
            @wakeup_to_cpu_us = hist(($now - @wake[$target]) / 1000);
            delete(@wake, $target);
        }
        if (@off[$target]) {
            @off_cpu_us = hist(($now - @off[$target]) / 1000);
            delete(@off, $target);
        }
    }
}

END
{
    clear(@wake);
    clear(@off);
}
```

```bash
bpftrace runqueue.bt TARGET_TID
```

先输出直方图确认分布。需要和慢行匹配时，再让脚本只输出超过观察阈值的事件，包含原始纳秒时间及线程 ID。使用受支持的探针、权限与 tracefs/BTF，并尽量让 tracer 与目标进程分核。应用记录的每一行仍是尾延迟统计的样本。 [bpftrace 0.26 语言手册](https://bpftrace.org/docs/release_026/language)

## 归因时输出什么

| 观察 | 先检查的成因 | 最小对照 |
|---|---|---|
| `forward` 小，`start_lag` 大，且随行号持续增大 | 输入速率过高，或者取行、复制、处理之外的服务总时间已超过周期 | 降线频，把采样拷贝加进服务账本，绘制 backlog 对行号曲线 |
| `forward` 小，`start_lag` 偶发尖峰 | sleep 超时唤醒、线程抢占、CPU 中断、后台任务 | 对齐 wakeup、上核和慢行，单核固定 vs 默认调度，核对两者测量扰动 |
| CPU 阶段宽、热点在 NumPy copy 或输入转换，cache 指标随布局变化 | 数据布局/临时分配导致额外数据搬运 | 保留同模型及输入，替换成预排布或预分配版本，比较明确的载荷字节和延迟 |
| 算子均值小，固定班次背景更新时 P99 变大 | 更新和评分竞争 CPU/内存或更新屏障 | 保持相同快照语义，切换更新串并行或发布节拍，记录模型版本年龄 |
| GPU kernel 短，CPU 到 score 间隔长 | 凑批、H2D、GPU 排队、同步、D2H 或主机事件线程 | 对照 batch=1、pinned buffer、只回传证书，测 host 与 GPU 关联的原始区间 |
| 行和 GPU 时间都稳定，缺陷报警仍慢 | 采集/曝光、到首个有效信号、行偏移、多行证据、PLC 或消息发布 | 同一对象、同一触发时基对照单行规则、曝光设置和报警输出端 |

最终每个配置报告总延迟分布、主要阶段的平均工作量和分位数、最慢样本的逐行/逐件关键路径、质量与负载。对同一条关键路径可报告实际各段时间，重叠的阶段只算一次。一般的归因写成“观察到的差异、候选原因、干预后是否在固定质量下复现”。

## 本机先导验证

2026-11-20 CST，Ryzen 7 7800X3D，Fedora 45，Linux `7.3.4-300.fc45.x86_64`，perf 同版本，bpftrace 0.26.0。Git 基点 `6d4be98`，工作区有现有测速改动。主机工具实际显示 `CLOCK_MONOTONIC`。先导脚本、命令说明和原始输出路径见本节末。

【已验证实验结论】固定 **500 行/秒**，ERX 处理 500 px × 200 bands、512 条合成输入。NumPy 整数 cube 为 `(pixel, line, band)`，本机 int64。立体数组由 `default_rng(20261120)` 生成，投影随机状态同样设置 20261120。绑逻辑 CPU 4，OpenBLAS/OMP 单线程，投影 5 维、EMA 0.1、预热 99 行、行内标准化关闭。先进行 128 次热身，重置背景后测有效输出 414 个。记录的是**软件回放的单次先导**，分段探针用 Python 包装，热身、缓存和埋点均可能影响耗时。

| 阶段 | 均值 µs | P50 µs | P95 µs | P99 µs |
|---|---:|---:|---:|---:|
| 计划到达至开始取行 | 56.46 | 56.41 | 58.33 | 58.71 |
| `Sampler.get_sample()` | 50.74 | 50.10 | 55.80 | 62.56 |
| `random_projector.transform()` | 231.93 | 223.48 | 273.36 | 288.91 |
| `np.cov()` | 33.67 | 32.20 | 40.69 | 43.05 |
| Cholesky、求解和范数 | 44.21 | 41.59 | 54.46 | 58.14 |
| `forward()` 其余项及包装开销 | 19.47 | 19.05 | 23.12 | 25.16 |
| **完整 `forward()`** | **329.28** | **318.00** | **386.53** | **415.82** |
| **计划到达到出分** | **436.48** | **425.92** | **495.03** | **520.75** |

这轮平均工作量中，投影约占 `forward()` 的 **70.4%**、约占计划到达到出分的 **53.1%**。取行约占完整软件时间的 **11.6%**。约 56 µs 的启动滞后仍包含 sleep 唤醒误差和潜在调度延迟，尚无 trace 把两者拆开。投影内部校验、类型转换和乘法的各自耗时也尚未拆分。现有证据支持先测这两条路径，再决定要不要更换 Cholesky 或用 C++/CUDA 融合。

【已验证实验结论】另一轮无节拍 `perf stat` 成功统计了用户态 PMU。16,384 行热循环耗时约 5.0 秒，整进程约 27.06 G user cycles、52.99 G user instructions，进程级 IPC 约 1.96。独立的一轮计数得到分支失误约占所选分支事件的 1.62%，通用 cache-misses 约占 cache-references 的 12.34%。这些都是本机事件定义下的整进程统计，含 Python 启动、分配和预热。工具把软件事件显示为 `:u`，本轮零切换/迁移数不用于证明调度无干扰。

【已验证实验结论】无调用栈的 `perf record -e cycles:u -F 199` 成功采到 1,173 个样本，无报告丢样。热点包括 CPython 求值循环 16.72%、NumPy 跨距读取到连续数组 12.15%、`memmove` 11.51%、NumPy long 转 double 9.63% 和 SciPy 稀疏乘法 `csr_matvecs_thunk` 2.19%。百分比是整进程用户态 cycles 的采样权重，不能与分段 wall time 相加。平面采样无法追溯每个 copy 的上层调用者。要验证投影内转换占多少，下一轮固定同一投影矩阵，对比预排布行、预转换输入和现有路径。

DWARF 调用栈采样报性能监控访问受限，`perf sched` 无法读取调度 tracepoint，bpftrace 枚举报权限不足。Nsight Systems 版本可读，`nvidia-smi` 未能与驱动通信。调度、GPU、相机和物理报警均未测得。

先导脚本与输出在本机临时目录 `/tmp/hyperad-latency-pilot.YScrEF/`。脚本 SHA-256 为 `e8dc7f0c987e3398ca10f1f811d07c48dc410583173f980d6e6e17160edf1fcb`。脚本按以下方式重跑。这里的 `perf stat` 启动整个进程，`LATENCY_PILOT_MODE=stages` 单独分段。

```bash
pilot=/tmp/hyperad-latency-pilot.YScrEF
env PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    LATENCY_PILOT_MODE=stages taskset -c 4 .venv/bin/python "$pilot/pilot.py"

taskset -c 4 perf stat -x ';' \
    -e task-clock,cycles:u,instructions:u,context-switches,cpu-migrations,page-faults \
    -- env PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    .venv/bin/python "$pilot/pilot.py"

taskset -c 4 perf record -e cycles:u -F 199 -o "$pilot/flat-repeat.data" \
    -- env PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    .venv/bin/python "$pilot/pilot.py"
perf report --stdio --no-children --sort dso,symbol -i "$pilot/flat-repeat.data"
```
