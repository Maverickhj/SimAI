# SimAI 论文的通信测量口径：三种真值，三种比较对象

**不能拿论文的 98.1% 判断四卡 Analytical 的通信列是否准确。** 论文把物理集群作为 ground truth；图 6、7 比的是给定消息尺寸下的 **collective 总线带宽**，图 9 比的是**真实 LLM 的单次迭代时长**，Nsight Systems 则明确用于**核对操作依赖**。这三种证据回答不同问题。论文没有报告当前开源 Analytical 在这些实验上的误差，也没有给出把训练 trace 的某个计时列转成图 6、7 真值的规则。

原文：Wang 等，[USENIX NSDI ’25 论文页](https://www.usenix.org/conference/nsdi25/presentation/wang-xizheng-simai)，正式刊页 541–558。以下 `p.` 是**刊页**；链接指向[正式 PDF][paper]（首页为封面）。[作者版 PDF](https://ennanzhai.github.io/pub/nsdi25spring-simai.pdf) 无封面，图 5 在第 8 页，图 6–9 在第 9 页。

## 1. 真机和模拟器分别提供什么

| 比较对象 | 原文明确给出的来源和用途 | 不应当据此认定 |
|---|---|---|
| 训练通信序列和依赖 | SimAI-WG 在单机上让 Megatron / DeepSpeed 看到目标规模，跳过 NCCL 的真实通信，生成计算子模块、collective 和 P2P 操作序列。依赖依据并行框架确定，另用 **1,024 GPU 上的 NVIDIA Nsight Systems** 核对；图 2 区分严格先后与可重叠关系。[§3.2.1，pp. 544–545，图 2][wg] | WG 发出了真实流量；或作者用 Nsight 时间线中所有 NCCL kernel 时长之和作为所有图的真值。 |
| 通信微基准（图 6、7） | 物理集群的 `GroundTruth` 曲线和模拟器曲线，在三种操作（AllReduce、AllGather、ReduceScatter）、不同消息尺寸和拓扑上比 **Bus Bandwidth (GB/s)**。这属于算子级扫点；横轴是 Data Size (MB)，不是训练 step。[§4.1–4.2，pp. 548–549，图 5–7][eval] | 图上画的是 NCCL API 的 CPU 调用耗时、某 rank 的 GPU kernel 时间、墙钟暴露通信或原始 NIC 计数器。论文未标出具体采集器。 |
| 计算时间 | 对已有 GPU，在对应 GPU 上测子模块执行时间录入 SimAI-CP；需要时再拆成细粒度 kernel。对没有实物的 GPU，SimAI-CP-Model 才以计算或内存瓶颈分类估算。图 8 用 GPT-3 175B 的计算与真机比较。[§3.3，pp. 545–546，表 4][cp]；[§4.3，pp. 548–549，图 8][figs] | 表 4 是通信耗时库，或 CP-Model 是 Analytical 的网络模型。 |
| 端到端迭代（图 9） | 物理集群运行与 workload 的**模型、框架、NCCL 参数匹配**的真实 LLM 任务；模拟和实物使用相同的机内、机间拓扑。ASTRA-sim 是对照模拟器，通过适配器读取 SimAI-WG workload，不是真值。[§4、§4.1，p. 548][eval]。图 9 的纵轴为 End-to-End Duration (µs)，柱分 TP Comm、DP Comm、Computation。[§4.4，p. 549，图 9][figs] | 端到端迭代等价于全部 NCCL kernel 时长之和，或图 9 的彩色段给出了每次 collective 的精度。 |

## 2. 验证尺度与误差的分母问题

两套真机均为 **128 台 × 8 GPU**，机间均为多 rail、fat-tree、RoCEv2。A100 每机 4 张 ConnectX-6（每张 2 × 100 Gbit/s，两 GPU 共享一张 NIC），机内 NVLink 标称 600 GB/s；H100 每机 8 张 ConnectX-7（每张 2 × 200 Gbit/s），机内 NVLink 标称 900 GB/s。论文说多 rail 机间 collective 由同 rail 的 ranks 成组；因此**集群 GPU 总数不自动等于某个通信组的 rank 数**。物理链路规格不是 collective 的实测 busbw。[§4.1–4.2，p. 548，图 5][eval]

| 证据 | 图上实际比较的范围 | 作者报告的偏差 |
|---|---|---|
| [图 6，§4.2][figs]：机内通信 | A100/H100，8 MB 至 8 GB（图轴最右为 8192 MB），三种 collective；AllReduce 还有单列的 H100_Ring 曲线。图注说明机内结果与集群规模无关。 | 正文紧随图 6 报告 **平均偏差**：SimAI 的 A100 **3.9%**、H100 **2.3%**；ASTRA-sim 分别 74.8%、51.7%。不是每个消息尺寸的误差上界。 |
| [图 7，§4.2][figs]：机间通信 | 三列为上述三种 collective，三行为 **128 / 512 / 1,024 GPUs**，同样按消息大小画带宽。 | 作者用 **ASTRA-sim** 的 A100、8 MB AllGather 举例：128 GPU 的 *simulation timing error* 为 45.9%，512 GPU 为 530.2%。这不是 SimAI 的误差；原文未另给图 7 的 SimAI 全点平均数。 |
| [图 8，§4.3][figs]：计算 | GPT-3 175B；A100、H100、H20，按 kernel 分解计算时间。 | 已有 GPU 的 SimAI-CP **总计算时间**差为 0.5%–3.1%；CP-Model 为 13%–15%。H20 在本图中，不属于图 9 的两套验证集群。 |
| [图 9，§4.4][figs]：迭代 | A100/H100 各 128、512、1,024 GPU，展示 GPT-3 13B、GPT-3 175B、LLaMA 65B。论文说运行了全部 workload，但图中只列这三款。 | 端到端 iteration time 相对真机的 deviation **小于 3.9%**（正文也写 1,024 GPU 下 gap 小于 4%）。不是 TP/DP 通信项各自小于 3.9%。 |

[摘要](https://www.usenix.org/conference/nsdi25/presentation/wang-xizheng-simai)的 “an average of 98.1% alignment” 和[引言 §1，p. 542][intro] 的 “average deviation of only 1.9%” 都概括**多种测试场景**。原文没有给出可复算的点集、每点误差的显式公式（带宽还是时间、是否取绝对值）、平均权重或置信区间。图 7 的纵轴虽是带宽，正文举例却明确用了 *timing error*。对同一消息 `B ∝ 1/t`；例如仿真时间比真机长 1 倍时，时间误差为 +100%，带宽误差为 −50%。不能从这一对百分数反推作者的聚合公式，也不能将其写成逐笔通信的 SLA。

## 3. 论文模拟的网络不等于 Analytical

- **论文路径：** SimCCL 拦截 NCCL 初始化与 collective 接口，读取描述 GPU、NIC 和 PCIe switch 的拓扑，建立机内/机间通道，保留算法/通道选择对流量的影响；跳过真实数据传输，生成含发送 rank、接收 rank、字节数和路由的 P2P 通信。以 PXN 为例，`1 → 0 → 8` 保留为两段 flow。SimAI-CM 在基于 **NS-3 的分组级离散事件网络**上求通信时间；UNISON 与无锁上下文优化加快仿真。它不是用额定带宽直接除字节数，也不声称模拟了全部软件/NIC 细节：作者在小消息讨论中点名未模拟 libibverbs 等运行时和 NIC 流水线。[§3.4，pp. 546–547，图 3][net]；[§3.5，pp. 547–548][speed]；[§4.2，p. 548][eval]。
- **仓库对应：** [当前仓库 README 的模式说明](../../README.md#scenario)将 `SimAI-Simulation` 定义为使用 ns-3 的细粒度路径，`SimAI-Analytical` 则抽象网络细节、用 busbw 估算 collective 时间。从建模方式看，**Simulation 对应论文的通信路径，Analytical 不对应图 6–9 中一个单列受测系统**。对应的是方法，不是对当前二进制、GPU、拓扑或参数的复现认证。图中的 ASTRA-sim 是另一对照系统，不是仓库的 `SimAI-Analytical`。

## 4. 未披露什么，本地如何作可审计的比较

1. **微基准及采集器。** [§4.2 和图 6、7][eval]未给出 benchmark 可执行文件、命令、版本、dtype、in-place/out-of-place、warm-up/重复次数、计时起止、同步位置、rank/time 聚合或每点原始样本。文中提到的 Nsight Systems 用在依赖确认；没有证据把图 6、7 具体归因为 `nccl-tests`、AICB、PyTorch profiler、CUDA Events 或 Nsight。§3.2.2 的 [benchmark suite 与表 3][cp] 是模型与框架的选型，不是这些通信微基准的命令。
2. **带宽换算。** 论文标了 MB/GB/s，但没有列出精确 byte 约定及换算算法。作为**本地可独立指定的口径**，[NVIDIA nccl-tests 的带宽定义](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)是 `algbw = S/t`；AR 的 `busbw = algbw × 2(N−1)/N`，AG/RS 为 `algbw × (N−1)/N`。其中 `N` 是组大小；AR 的 `S` 为每 rank 的完整输入，AG 为完整输出、RS 为完整输入，均用 bytes。报告须注明除 `10^9` 得 GB/s 还是除 `2^30` 得 GiB/s。这个约定可用于本地归一化，**不是**论文已采用该工具的证据。
3. **训练计时边界。** [§4.4、图 9][figs]未给 wall-time 边界、重叠如何归入分项、是否跨 rank 取最大、是否剔除首轮、是否包含 optimizer/数据等待等可复算细节。[§6.1，pp. 550–551][experience]只说其集群观测到端到端波动限于 5%、通信约占总时间 30%，为稳定估计向 CP/CM 输入平均参数；这不是图 6–9 每个点的采样协议，也不是其他集群的通信占比。
4. **对本地四卡调查的约束（建议，非论文结论）。** 先按 `(op, 组内 ranks, 逻辑 bytes, dtype, 放置/拓扑)` 对齐独立微基准，再比较同义耗时和换算的带宽；保留方向与单位，例如 `时间偏差 = (t_sim − t_real) / t_real`，与带宽偏差分别列。对训练 trace 另记每 rank 的 GPU 集合通信区间、与计算的重叠及完整迭代墙钟，不拿宿主 enqueue 或跨 rank 的 kernel 时长和直接对图 9。四卡 L20Y、Qwen3.5 和小于图 6/7 尺寸范围的调用，均须以本地匹配观测验证，不能继承论文平均精度。

[paper]: https://www.usenix.org/system/files/nsdi25-wang-xizheng-simai.pdf
[intro]: https://www.usenix.org/system/files/nsdi25-wang-xizheng-simai.pdf#page=3
[wg]: https://www.usenix.org/system/files/nsdi25-wang-xizheng-simai.pdf#page=5
[cp]: https://www.usenix.org/system/files/nsdi25-wang-xizheng-simai.pdf#page=6
[net]: https://www.usenix.org/system/files/nsdi25-wang-xizheng-simai.pdf#page=7
[speed]: https://www.usenix.org/system/files/nsdi25-wang-xizheng-simai.pdf#page=8
[eval]: https://www.usenix.org/system/files/nsdi25-wang-xizheng-simai.pdf#page=9
[figs]: https://www.usenix.org/system/files/nsdi25-wang-xizheng-simai.pdf#page=10
[experience]: https://www.usenix.org/system/files/nsdi25-wang-xizheng-simai.pdf#page=11
