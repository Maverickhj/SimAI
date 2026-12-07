# Qwen3.5-9B SFT → SimAI 标定方案：在四卡上回放一个真实训练步

**要验证的不是“能否生成 CSV”，而是：同一个 pack 的同一串计算和 collective，在 Analytical、ns-3 与真机之间能对上多少时间。** 先验证两个后端的时钟与单笔通信，再做 GSM8K、Geometry3K 各一个 1K 金丝雀，通过后才扩到 4K/8K。实现顺序见 `docs/archive/SIMAI_MEGATRON_BRIDGE_标定_执行计划.md`。本文中的已有证据来自 [512-token CORD-v2 实测](Qwen3.5-9B-SFT-profiler实测.md)和模拟器探针；它们不是六个 packed case 的结果。

## 1. 固定实验对象

四张同机 L20Y，BF16，`TP=4, PP=DP=CP=1`，SP、重计算关闭，保留 ViT 和 1 层 MTP。每个 optimizer step 消费一个物理 `[1,S]` pack：`MBS=GBS=GA=1`，`S ∈ {1024,4096,8192}`。两种数据使用同一模型；GSM8K 无图，Geometry3K 每道题一张图。比较的对象是冻结输入上的模型 F/B（前向和反向），另列完整 optimizer step 和两者的差。

- 按真实处理后长度降序、同长按原行号升序做 first-fit decreasing；选真实 token 和最大的箱，同分取最先创建的。manifest 固定原始行号、题序、每段长度 `Lᵢ`、逻辑和物理边界、监督 token 数、图像顺序和 `grid_thw`。基线与 profiler 使用同一 pack、权重、配置和数据搬运策略。
- **同 S 不等于同工作量。** 按既有训练集长度表复算，8K 的 GSM8K 选中 17 题；Geometry3K 选中 18 图、7453 个视觉 token。约 31 图是 Geometry3K 8K **所有箱的均值**。报告 `ΣLᵢ²`、视觉网格及 patch 数，结果只对该 manifest 有效。若处理后长度不同，重新装箱并生成新 manifest。
- 现有 `PP=1` 的 Analytical 探针把同一 workload 从 `ga: 1` 改为 `ga: 4`，总计算仍是 1000 µs。`ga` 不是重复回放开关。未来测多 microbatch 或 TP×PP，须固定一组 pack，另建 F/B、流水通信与每 step 一次的更新调度，并重新采集。

## 2. 先验证两只时钟，再测网络

**workload 计算输入是整数 ns tick；两个后端的 EndToEnd CSV 时间列是 µs；size 是 bytes。** [解析器](../../astra-sim-alibabacloud/astra-sim/workload/Workload.cc#L1284)直接读取 `Tick`，[时钟定义](../../astra-sim-alibabacloud/astra-sim/system/Common.hh#L17)和[报告换算](../../astra-sim-alibabacloud/astra-sim/workload/Layer.cc#L387)决定输出单位。已有 Analytical 单行探针 `1000000 → 1000`；事件后端历史样例输入 [`556000`](../../example/microAllReduce.txt#L3)，输出 `556.000000`。新构建都要通过同一个 **1 ms 纯计算**探针；比较 `fwd compute` 而非要求含调度开销的总时钟严格相等。

**旧 ns-3 包不能用于绝对耗时标定。** [发流路径](../../astra-sim-alibabacloud/astra-sim/network_frontend/ns3/entry.h#L129)在查 ns 延迟表或读取 `AS_SEND_LAT` 后又乘 1000，再交给 `Time(...)`；[此版本默认分辨率是 ns](../../ns-3-alibabacloud/simulation/src/core/model/time.cc#L203)。历史 8 卡 smoke 的 16 MiB Ring LL128 是 222.699 ms，仅 `14 × 15.9 ms` 已解释 222.6 ms。执行阶段应删除二次缩放、显式 `NanoSeconds(send_lat)`，重建并归档新 ELF 和依赖。用指定延迟的单笔 TP4 AllReduce 验证发流时间差、rank、协议、bytes 与完成事件；不能用调带宽掩盖时钟错误。

真机 `nvidia-smi topo -m` 的四卡两两为 `NV8`。仿真使用 **等效**单机四卡 NVSwitch 拓扑；拓扑名中的 L20Y 不会让 ns-3 自动获得 L20Y 的专属算法参数。归档真实拓扑、NCCL 算法/协议及仿真链路。带宽分两套标定：

- Analytical 同机 Ring AR：传 `-nv` 的数值按 **GiB/s**（[公式](../../astra-sim-alibabacloud/astra-sim/workload/Layer.cc#L1022)）。用独立四卡 collective 微基准，`busbw_GiBps = 2*(N-1)/N * payload_bytes / seconds / 2^30`。小消息另测：此版本 TP4 对 `1 < bytes < 1 MiB` 使用固定延迟。
- ns-3 的 `-nvbw` 是**每条拓扑链路的十进制 Gbit/s**。从硬件链路与独立多尺寸微基准约束速率和延迟；端到端 busbw 不是链路线速。预先划分拟合与留出尺寸，覆盖小消息及 8/32/64 MiB；各后端单独锁参，训练 case 的误差只用于验证。

## 3. 从真实调用生成计算、通信两本账

不用 AICB 的 `MockedMegatron` 层均值代替实测。保留其 workload 格式；拟在 `tools/qwen35_workload.py` 从以下原始记录生成事件行：

1. **计算账 `kernels.csv`：**按 `(case, run, step, rank, invocation, phase)` 保存 kernel 标识、stream、起止 ns、归属证据；每个 kernel 只归一次。阶段区分 `fwd/dgrad/wgrad/joint_bwd`、通信、层外工作、未归属。展开模型包装，按 hybrid pattern 与模块实际类型识别 GDN、全注意力、FFN（FFN 也有 `self_attention=IdentityOp`）。kwargs-aware 前向范围按调用编号；反向通过 autograd 对应关系、TE dgrad/wgrad GEMM 范围和 CUDA launch 归属。该 recipe 的 `delay_wgrad_compute=false`，`backward_dw()` 和成对 full backward hooks 都不足以计量真实 wgrad。融合的反向保留为 `joint_bwd`，漏采不以同类中位数填补。
2. **通信账 `collectives.csv`：**每个 rank 每次逻辑调用一条，记录发起序号、调用实例、阶段、group/ranks、op/reduction、dtype、输入/输出元素数、逻辑 bytes、算法/协议（能观测时）、对应 NCCL kernel 和耗时。以实际调用实参或有 shape 的 trace 为准。AllReduce 取单 rank 归约张量；AllGather/ReduceScatter 要同时记录分片和完整张量，按后端消息约定核对，不能统一乘 TP。四个 rank 是同一次组操作的四个观察值，不是四倍 workload。
3. **两种时间分开对账：**按步、按 rank 区分 kernel 时长和、GPU 时间区间并集、重叠及完整 wall time；先按步求和再做稳态统计。NCCL 时间不写入计算列。显式追踪 final norm、视觉插入/MRoPE、两次 head/CE、梯度收尾和 optimizer；未能归属的算子保留 ID、数量和时间。无 profiler 基线独立记录 F/B 窗口与完整 step；重叠或主机空档不归入“通信”。

表 1 给出检查 trace 的预期，不是用来合成事件的公式。结构依据见[模型调用链](Qwen3.5-9B-SFT-Transformer层调用链.md)。

| 调用位置 | 预期核对项（TP4、SP 关） |
|---|---|
| 主干 24 GDN、8 全注意力、32 FFN | `out_proj/o_proj/FC2` 行并行前向归约输出；列并行 `in_proj/QKV/FC1` 反向归约 dgrad。标准 BF16 `[S,1,4096]` 每笔为 8/32/64 MiB。行并行分片权重没有相应的 TP wgrad AR；DP=1 不等于 wgrad 计算为零。 |
| 主任务与 MTP | 按调用区分两次 embedding、两次共享输出模块及对应 CE。embedding 前向归约与输出投影 dgrad 归约不同；查 MTP `eh_proj` 的 AllGather、更宽的 dgrad，以及词表 CE 的 FP32 MAX/SUM。不能把这些归入一次残差 AllReduce。 |
| Geometry3K 视觉塔 | patch、27 个 ViT 块、merger 及视觉写回；同一块内 attention 与 MLP 各有投影。按实际 patch 数、视觉宽度、合并后的网格逐笔计；GSM8K 无非空视觉前向。 |

**表 1：投影类型解释通信发生在哪里，trace 决定发生了几次以及每次的字节数。**

## 4. 两个后端共用的回放契约

以下是完整的 1 ms 纯计算探针，也是生成器的格式测试输入：

```text
HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: 4 ep: 1 pp: 1 vpp: 1 ga: 1 all_gpus: 4 checkpoints: 0 checkpoint_initiates: 0
1
probe -1 1000000 NONE 0 0 NONE 0 0 NONE 0 0
```

第二行是**回放行数**，不等于模型层数。其后 12 列为 `name depen fwd_ns fwd_op fwd_bytes ig_ns ig_op ig_bytes wg_ns wg_op wg_bytes update_ns`。生成器严格校验 header、12 列、整数范围、`NONE ↔ bytes=0` 和 GPU 数；末列默认 0（通信回调延迟，不是 optimizer 耗时）。统一保存原始 ns；若导入 µs，唯一换算点为 `round(us * 1000)`。

[调度器](../../astra-sim-alibabacloud/astra-sim/workload/Workload.cc#L793)正序执行 FWD、逆序执行反向，每行每阶段只有一个通信槽；`depen` 不提供任意 DAG。按实测调用顺序拆行，必要时使用仅前向或仅反向的事件行，保持 collective 之间的计算位置。FWD/IG 的裸 collective 表示 TP，WG 的裸归约表示 DP，本实验 WG 通信取 `NONE/0`。以 `rows.csv` 绑定零基行号、槽、原始事件与 bytes。不可分的 `joint_bwd` 只作为一段计算编码一次并标记承载槽，不能解释为已测得的 dgrad；若不能保持通信边界，标记该段不可回放。记录小消息 FWD 被后端抬到 4096 B 等差异，以及串行回放丢失的重叠。

## 5. 如何决定能否扩到六组

表 2 是执行门槛；真机输入、模型结构、事件序列或时钟不对，不能以“总时间接近”代替通过。

| 门 | 放行证据 |
|---|---|
| 前置：后端探针 | 两后端纯计算列均为 1000 µs；修正后的 ns-3 单笔 TP4 AR 有正确延迟单位和完整 flow；Analytical 单笔 AR 与同单位公式一致。 |
| M0 输入与结构 | 两个 1K case 的四个 rank 在模型入口核对 pack 摘要、THD 逻辑/物理边界、监督 mask、网格；用独立满包/尾填充双题样例验证跨题隔离。主干、主/MTP 调用、视觉分支及每笔 collective 都有对应证据。 |
| M1 计算 | 纯计算 workload 分阶段、按总量对账选定 rank/step 的非 NCCL GPU 账，误差只允许报告舍入；另列 joint、未归属和并发部分。关键调用漏采则失败。 |
| M2 通信 | 纯通信 workload 按 op/group/次序/bytes 一对一核对；比较逐槽 **total comm** 与真机 collective 耗时。另报 exposed comm；保留独立微基准留出点的误差，禁止用验证集回调参数。 |
| M3 时长 | 同一份完整 F/B workload 经两后端回放，对照无 profiler 的同 pack 稳态 F/B；另报 optimizer step、层外开销及残差。只有实际覆盖这些阶段，才能称为完整训练步预测。 |
| M4 跨数据对照 | 同 S 分列视觉工作、各段长度平方和、主干和层外差值。两组 1K 通过上述检查后再扩到 4096/8192；OOM 原样留档，不关闭个别 case 的 MTP。 |

**表 2：M0–M2 证明回放的内容正确，M3–M4 检验模型的解释范围。**

NAS 布局：`inputs/simai-qwen35/<case>/{manifest.json,pack.pt}` 存冻结输入；`runs/<run-id>/` 下 `gate/`、`calibration/`、`<case>/` 分开存探针、独立标定、训练与仿真。记录 Bridge/Core/SimAI/SimCCL 与镜像版本、补丁、ELF/库、拓扑、配置、输入及 workload 哈希。`comparison.md` 必须能追溯到同一个 pack 和同一份 workload 在两个后端的输出。

首轮实测：[NAS 实验报告](../../../runs/q35-cal-20261125T151305Z/comparison.md)（按上面的 NAS 布局挂载后可打开）。时钟与单笔 TP4 AR 探针通过，但独立 32 MiB BF16 AR 的实测为 6.546 ms，Analytical 为 0.934 ms，ns-3 为 0.547 ms。该结果不支持用锁定参数预测训练时长；4K/8K 仅冻结输入，不启动训练。