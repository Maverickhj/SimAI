# Qwen3.5-9B SFT → SimAI 标定方案（TP4 / 4 GPU / packed 1K–8K）

目标：把 Megatron-Bridge 上**实测**的 Qwen3.5-9B SFT 单步（TP=4，DP=PP=1，packed 序列 1K/4K/8K，GSM8K 与 Geometry3K）拆成算子时间与通信量，生成 SimAI workload，分别交给 **Analytical** 和 **ns-3 事件驱动** 两个后端，并用实测单步做闭环校验。本文是方案，不含尚未跑出的数字；已核对的 SimAI 行为标注为“已核对”。

## 1. 为什么不能直接复用 AICB 的 Megatron generator

AICB 的 `SimAI_training_workload_generator.py` 用 `MockedMegatron` 建模，按 `attention/mlp` 等**少数几类**取平均，且不识别 Qwen3.5 的三类热路径（Gated DeltaNet、全注意力、dense FFN）、视觉塔与 MTP。实测已确认单步包含 **24 个 GDN mixer、8 个全注意力、32 个 FFN**（另有 1 层 MTP；Geometry3K 还多 27 个 ViT 块）。用它的 `--comp_filepath` 只能得到粗粒度平均值，无法回答“GDN 与全注意力各占多少、TP 归约在哪些层后发生”。

因此本方案**不改 aicb 子模块**，而是在 SimAI 仓库新增一个生成器，输出与 AICB 兼容的 workload 文本格式。已核对的解析契约：首行为 `HYBRID_TRANSFORMER_FWD_IN_BCKWD` 加 `model_parallel_NPU_group/pp/vpp/ga/all_gpus/checkpoints` 字段；第二行为层数；每层 12 列 `name, depen, fwd_compute, fwd_comm, fwd_size, ig_compute, ig_comm, ig_size, wg_compute, wg_comm, wg_size, wg_update`。时间列单位是 **µs**，尺寸列是 **bytes**。

## 2. 数据流

```mermaid
flowchart LR
  A[Megatron-Bridge 4-rank SFT<br/>TP4 · m 个 pack] --> B[逐层 record_function<br/>+ backward_dw 计时]
  B --> C[measure.csv<br/>每层 fwd / ig / wg µs<br/>+ NCCL 实测 µs]
  B --> D[trace 里每层 collective<br/>shape → 逻辑字节数]
  C --> E[qwen35_workload.py<br/>64 个 position + ViT + MTP]
  D --> E
  E --> F[workload_*.txt]
  F --> G[SimAI_analytical<br/>-g 4 -g_p_s 4]
  F --> H[SimAI_simulator + ns-3<br/>4g 单机拓扑]
  C --> I[实测单步基线]
  G --> J[计算/通信/端到端对照]
  H --> J
  I --> J
```

**图 1：采集一次，生成一份 workload，两个后端共用；实测单步只用于校验，不参与仿真本身。**

## 3. 采集契约

采集在现有容器内进行，复用已跑通的启动方式（`runs/q35-step1/train.sh` 的四卡 `torch.distributed.run`），每个 (数据集, S) 组合**单独一次运行**：`train.train_iters=8`，预热后取 5 个稳定步的中位数。不要用带 profiler 的轮次作为性能基线。

**必须测的 6 个点**：GSM8K×{1K,4K,8K}、Geometry3K×{1K,4K,8K}。每点是“一个 pack = S 个 packed token”，`micro_batch_size=1`；若后续要测 m 个 pack 的流水，仿真侧改 `ga`，无需重复采集。

采集器需要在现有 `torch.profiler` 基础上加两类范围，**不改 Bridge/Core 源码**，用一个测量 harness 注册 hook：

- 每个 decoder position（`G`/`*`/`-`）、每个 ViT 块、merger、MTP、embedding、输出头，用 `torch.autograd.profiler.record_function` 包 forward；
- 用 `register_full_backward_pre_hook`/`full_backward_hook` 包 backward，并 monkeypatch `TELinear.backward_dw` 单独记 `wg` 区间，则 `ig = 层 backward 总时长 − wg`。

表 1 是 `measure.csv` 的列约定；`layer_id` 必须能在 workload 里按序复原。

| 列 | 含义 | 约束 |
|---|---|---|
| `case` | `gsm8k-1k` 等 | 与 manifest、输出目录同名 |
| `layer_id`, `kind` | position 序号；`gdn`/`attn`/`ffn`/`vit`/`merger`/`mtp`/`embed`/`head` | 一个 pack 内每层一条 |
| `fwd_us`, `ig_us`, `wg_us` | 该层三个阶段 GPU 时间中位数 | 已扣除 `nccl*` kernel；不扣 profiler 自身开销以外的任何东西 |
| `ar_fwd_bytes`, `ar_ig_bytes` | 该层 TP 归约每次的逻辑 payload | 由 trace 的输入/输出 shape 算出，**不是实测时长** |
| `nccl_fwd_us`, `nccl_bwd_us` | 该层 NCCL 实测时长 | 只作校验；不得写进 compute 列 |

**表 1：compute 与 comm 分列，避免把 NCCL 时间既算进计算又算进通信。**

计算规则：`S` 为 pack 的物理 token 数；`H=4096`；BF16 下 TP 归约 payload 为 `S×H×2` 字节，即 **1K/4K/8K 对应 8/32/64 MiB**。表 2 列出 TP=4、DP=1 时的集体通信归属（按 Megatron 的列/行并行语义）。

| 位置 | 前向 | 反向 dgrad（`ig` 列） | 权重梯度（`wg` 列） |
|---|---|---|---|
| 列并行 QKV / FC1 / `in_proj` | 无 | TP AllReduce | 无（TP 组内） |
| 行并行 `o_proj` / `FC2` / `out_proj` | TP AllReduce | 无 | TP 组内 AllReduce |
| 词表并行 embedding / 输出头 | TP AllReduce | TP AllReduce | 无 |
| DP 梯度同步 | — | — | **DP=1，无通信** |

**表 2：解析器把前向/`ig` 列里的裸 `ALLREDUCE` 解释为 TP 组；`wg` 列的裸 `ALLREDUCE` 解释为 DP 组。因此 TP 侧的 wgrad 归约必须写在 `ig` 列，不能写进 `wg`，否则在 DP=1 时会被折叠成组号 1 的无效通信。**

每层一行示例（S=8K，注意力层）：

```text
attn_0	-1	<fwd_us>	ALLREDUCE	67108864	<ig_us>	ALLREDUCE	67108864	<wg_us>	NONE	0	100
```

一个 pack 的前向 TP 归约数应为 **24（GDN out_proj）+ 8（o_proj）+ 32（FC2）** 再加 embedding/输出头；此前实测单步看到 33 次 FC2、9 次 QKV、9 次 SDPA（= 32+1、8+1），可据此对账。8K 时 64 次 64 MiB 的归约是主要通信来源，1K 时降到 8 MiB。

## 4. 生成器

新增 `SimAI/tools/qwen35_workload.py`，输入 `measure.csv` + 模型配置（层数、`full_attention_interval=4`、MTP=1、是否含视觉），输出 workload 文本。核心规则：

1. **顺序**：`embed → [G, MLP]×3 → [attn, MLP] → …（32 个 HF 块，共 64 position）→ final norm/head`；MTP 块紧接 head 之前；Geometry3K 在 `embed` 之前插 27 个 ViT 块 + merger。ViT 的 TP 并行按实测登记，不套用文本层的结论。
2. **GA/microbatch**：`ga = num_microbatches`，`all_gpus=4`，`model_parallel_NPU_group=4`，`pp:vpp:ep = 1`，`checkpoints: 0`（无重计算）。多 pack 用 header 的 `ga` 表达，而不是把层序列复制 m 份——后者会改变 fwd/bwd 交织。
3. **缺失层**：某层实测缺失时用同 kind 的中位数填充，并在产物里写 `filled: <n>`；**不允许静默填 1µs**（AICB 的默认行为）。
4. **DP=1**：所有 `wg` 通信列写 `NONE/0`；如果实测在 4 卡上观察到跨 rank 的全量梯度同步，说明并行配置与记录不符，先查配置而不是改 generator。

## 5. 两个后端

两后端共用同一份 `workload_<case>.txt`，只改运行参数。已核对的 CLI：

```bash
# Analytical（计算时间来自我们的实测值，通信时间由带宽模型给出）
./bin/SimAI_analytical -w workload_gsm8k-8k.txt -g 4 -g_p_s 4 -nv <nvlink_busbw> -nic <nic_busbw> -r gsm8k-8k-

# 事件驱动
python3 …/gen_Topo_Template.py --ro -g 4 -gps 4 -gt L20Y -bw 400Gbps -nvbw <nvlink_bw>
./bin/SimAI_simulator -t 4 -w workload_gsm8k-8k.txt -n Rail_Opti_SingleToR_4g_4gps_400Gbps_L20Y -c …/SimAI.conf
```

**拓扑已实测可生成**：`--ro -g 4 -gps 4` 会产出 `Rail_Opti_SingleToR_4g_4gps_*`，其中 4 个 GPU 挂在 1 个 NV switch 下，TP=4 的集合通信不出机。生成器会同时创建一个用不到的 68 端口交换机骨架；对 TP-only 流量它不参与，不要从拓扑节点数推断“需要 73 台设备”。

`-nv/-nic` 填的是**实测可用的 busbw（GB/s 量级）**，不是拓扑文件里的 `Gbps` 数字。当前容器带宽尚未测，先用占位并在产物里标记 `uncalibrated`；Analytical 的绝对时间只有在校准后才可信，但**相对层贡献**与“是否有通信”已经可判。

## 6. 校验门槛

四道门，前一道不通过不进下一道；每道都留可复核产物。

| 门 | 检查 | 通过标准 |
|---|---|---|
| M0 形状 | workload 的层数、每层 `S`、comm 次数与 trace 对账 | 24/8/32（+MTP，+ViT）一致；1K/4K/8K 的 AR 字节数 8/32/64 MiB |
| M1 计算 | 关掉通信（全 `NONE`）后 Analytical 的总计算时间 vs 实测 GPU kernel 和 | 相对误差报出数值；偏差 >10% 时先查是否漏层或用错 S |
| M2 通信 | 只保留通信，Analytical/ns-3 的集合通信时间 vs 实测 NCCL 时间 | 给出比值；用于反推 busbw，不直接判“对/错” |
| M3 端到端 | 完整 workload 的单步 vs 不带 profiler 的实测单步 | 记录差值；DP=1 时 ns-3 的 TP 归约是主要可解释项 |
| M4 组合 | 同 S 下 GSM8K 与 Geometry3K 的差 | 应能由 ViT + 视觉 token 数解释，而不是整体缩放 |

**表 3：先证“结构对”，再证“时间接近”。** 只有 M0/M1 通过后，M2 的比值才可用来调 busbw；否则是在拟合一个错误的 workload。

## 7. 产物布局

`/opt/train_sim/inputs/simai-qwen35/` 放 manifest（每 case 的 pack 组成、逐题长度、图像网格）与 `measure.csv`；`/opt/train_sim/runs/<run-id>/{measure,analytical,ns3}/` 放 trace、workload、结果 CSV、校验表与版本记录（Bridge/Core/SimAI 提交、容器包清单）。每次实验保留 `case → workload sha256` 映射，M0–M4 的结果表由脚本生成，不手填。

## 8. 已知风险与取舍

- **每层反向拆分依赖 harness**：`ig/wg` 的划分来自 `backward_dw` 计时。若某个 TE 版本把 wgrad 融进 dgrad，两侧都会偏移；用 NCCL 计数与 M1 总和交叉验证。
- **packing 的注意力收益靠实测获得**：同一 S 下“很多短题”与“一条长题”的注意力开销不同，我们不为它建解析模型，直接测目标 pack；代价是换 manifest 就要重采。
- **视觉塔在 TP4 下的通信**未单独验证，先按实测登记；Geometry3K 的 8K pack 含约 31 张图，ViT 计算可能成为主导项，这会明显改变“通信占比”的结论。
- **Analytical 的 busbw 模型**是解析近似，与 ns-3 的逐流事件模型不应期待一致；两者都通过与同一实测基线对照来解释差异，而不是互相校准。
- 当前 4 卡是同机 L20Y，`-nv` 之外的链路在 TP-only 下不参与；若以后加 DP，需要重新生成拓扑与 workload。