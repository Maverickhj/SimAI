# MockedQwen35：从 Megatron 模型结构生成 SimAI workload

**状态：设计，非已实现接口。** 目标是在没有训练数据内容、模型权重、GPU、NCCL 或训练 trace 的机器上，从一份已解析的模型规格和一个 pack 的形状清单，生成 Qwen3.5-9B VL SFT 的单 microbatch、四卡 TP 前反向 workload。**生成的是算子调用和组通信，不是预测 CUDA kernel 序列。** 没有成本表也能回答“哪些位置通信、每笔多少字节”；只有计算成本覆盖完整，才输出含时间的 workload。

## 1. 两个入口，共用一种回放格式

选入口时先看问题：是复现已运行的一步，还是推导未运行的 pack？两者的输入依据见表 1。

| 入口 | 真相来源 | 能回答的问题 | 不应做的事 |
|---|---|---|---|
| 现有 [`tools/qwen35_workload.py`](../../tools/qwen35_workload.py) | 选定 rank/step 的 kernel、逻辑 collective 与四卡采集检查 | 已经跑过的这个 F/B 窗口做了什么 | 不改 `selected()` 准入，不给它喂伪造的 trace |
| 拟增 `MockedQwen35` | Bridge 模型规格 + Core/Bridge 算子规则 + pack shape；成本表可选 | 未跑过的 pack 应执行什么；换输入后通信与工作量如何变化 | 不把规格当耗时，不宣称知道 TE `auto` 最终选了哪种 kernel |

**表 1：实测入口从 trace 恢复已发生的事件，结构入口从模型和 pack 形状推导事件；两者输出相同的回放格式。**

沿用 AICB mock 的**符号执行思路**，不继承 [`SIMAI_workload.get_model_details()`](../../aicb/workload_generator/SimAI_training_workload_generator.py#L103)：它遍历模块、按类型归类且对共享对象去重，不能表示同一 head 调两次、函数式 SwiGLU 或 CE 内两次不同的归约。缺成本时也不能沿用其 `1` 的回退值。

**支持合同。** 首个配置族为全量训练的 dense 9B VL、BF16、TP=4（ranks 0–3），PP/DP/CP/EP/VPP=1，MBS=GBS=GA=1、MTP=1、SP/重计算/延迟 wgrad/提前 MTP backward 关闭。语言、视觉和 merger 均未冻结；输入是单个 THD pack，无视频或 DeepStack。先验收 1K 纯文本和图文；长度是形状参数，不把 4K/8K 自动标成已验证。范围从模型预处理与前向到 loss.backward 的模型梯度计算结束。无数据加载、H2D、优化器、梯度裁剪、指标日志窗口或流水气泡；**若指标计算实际在模型 forward 内发起通信，则在范围内**。不以 `ga` 头字段模拟调度。

### 本地依据：已跑通的配置探针

本设计以 `minimind-megatron-bridge` 容器**实际挂载的源码**为准：宿主的 `Megatron-Bridge` 挂载到 `/opt/Megatron-Bridge`，Core 在其 `3rdparty/Megatron-LM` 下，训练工作区挂到 `/opt/train_sim`。本次在运行中的容器读取到 Bridge HEAD `1ef9bfe2c91db4b962ed345783d0ccbc7a49837a`、Core HEAD `74f265977aba9d70a1b732ee24c3177b72584014`，Python 3.12.3、TE `2.16.0+b9d690e0`、Transformers `5.23.0`。**不是**历史 profiler 文档的 Bridge `c031e61d`。规则引用除 HEAD 外还应存实际源文件摘要，以覆盖未提交修改。

下列是从宿主复核配置的命令，不是拟议 CLI。它在容器中禁用网络模型查找、隐藏 GPU，不启动训练进程：

```bash
/ossfs/workspace/container-runtime/minimind/container exec \
  env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= \
  /opt/venv/bin/python -c '
import torch
from megatron.bridge import AutoBridge
from megatron.bridge.models.qwen.modeling_qwen35.model_config import prepare_qwen35_pipeline_config
c = AutoBridge.from_hf_pretrained("/data/hf/Qwen3.5-9B").get_model_config()
c.tensor_model_parallel_size, c.pipeline_model_parallel_size, c.context_parallel_size = 4, 1, 1
c.sequence_parallel, c.seq_length, c.mtp_num_layers = False, 1024, 1
s = c.hybrid_stack_spec().submodules
print(type(c).__name__, c.num_layers, c.hidden_size, c.ffn_hidden_size)
print(s.gdn_layer.module.__name__, s.attention_layer.module.__name__, s.mlp_layer.module.__name__)
print(s.attention_layer.submodules.self_attention.module.__name__)
print(c.vision_config.depth, c.vision_config.hidden_size, c.vision_config.intermediate_size)
print(prepare_qwen35_pipeline_config(c).hybrid_layer_pattern)
print(torch.distributed.is_initialized(), torch.cuda.is_initialized())'
```

实际结果：`Qwen35VLModelConfig, 64, 4096, 12288`；三个外壳依次为 `Qwen35HybridAttentionLayer / Qwen35VLHybridAttentionLayer / MLPLayer`，全注意力（causal GQA）内部为 `Qwen3VLSelfAttention`；视觉为 `27 / 1152 / 4304`；finalize 后 pattern 是八组 `G-G-G-*-` 加 `/*-`；两个初始化标志均为 `False`。隐藏 GPU 时可选 Triton kernel 的导入有告警，不阻塞规格解析；此探针没有运行任何算子。训练 overrides、融合策略与实际 64 个模块另对照[本地训练配置](../../../runs/q35-t1-20261126T085905Z/gsm8k-1024/baseline/config.yaml)和[运行时解析快照](../../../runs/q35-t1-20261126T085905Z/gsm8k-1024/baseline/resolved_config.json)，不把探针默认值当成训练配置。

## 2. 模块边界与主流程

建议在 `tools/qwen35_mock/` 按下节的职责分文件，以 `python -m tools.qwen35_mock` 为入口。唯一需要 Bridge/Core 环境的步骤是**导出规格**；它可以在准备环境执行一次，产物交给纯 Python 的离线生成环境。SimAI Analytical/ns-3 是文件消费者，不是生成器的库依赖。

图 1 展示规格导出后，哪些组件决定事件顺序，哪些组件只为事件补充耗时。

```mermaid
sequenceDiagram
    participant B as BridgeSpecExporter
    participant G as generate（CLI）
    participant S as NoPipelineSchedule
    participant M as MockedQwen35
    participant C as CostTable（可选）
    participant W as SimAIRowCodec
    B->>G: model_spec.json（可复用）
    G->>S: 已校验 ModelSpec、PackShape
    S->>M: 展开 mb0 的调用、依赖和显式反向规则
    M-->>S: 调用及其本地计算、TP collective
    S-->>G: 逻辑执行顺序的 events
    opt 需要计算时间
        G->>C: 仅按计算事件匹配 cost key
        C-->>G: 每个计算事件的 ns 和来源，或缺失项
    end
    G->>W: events、成本绑定、请求的变体
    W->>W: ComputeEvent → 一条计算 ReplayRow；timed 填 CostEntry.ns
    W->>W: CollectiveEvent → 一条通信 ReplayRow；填 op 和 logical_bytes
    W->>W: 按物理行序编码，每条 ReplayRow 写一行 12 列 Work_Item
    W-->>G: 文本和行映射；解码后按执行顺序核对
    G-->>G: 校验成功后发布目录；trace 可独立对账
```

**图 1：成本只绑定到计算事件；每个事件生成一个 ReplayRow，每个 ReplayRow 在所选 workload 变体中占一条 12 列数据行。**

命令面（**拟议接口，尚未实现**）。在上述容器中，以 `/opt/train_sim/SimAI` 为工作目录、`/opt/venv/bin/python` 为 Python；`HF_CONFIG_DIR=/data/hf/Qwen3.5-9B`，`PACK_MANIFEST` 例如 `/opt/train_sim/inputs/simai-qwen35/gsm8k-1024/manifest.json`。导出所用 overrides 来自同版 recipe 及调用方提供的显式配置，不要求先跑训练生成快照；已有快照只作对照。导出后 `generate` 也可在容器外同版 SimAI 源码下运行：

```bash
python -m tools.qwen35_mock export-spec --recipe qwen35_vl_9b_sft_config \
  --hf-config "$HF_CONFIG_DIR" --overrides "$RESOLVED_OVERRIDES" --out model_spec.json
python -m tools.qwen35_mock generate --spec model_spec.json --manifest "$PACK_MANIFEST" \
  --mode comm-only --out "$RUN/structural"
python -m tools.qwen35_mock generate --spec model_spec.json --manifest "$PACK_MANIFEST" \
  --mode timed --cost-table "$DEVICE_COSTS" --out "$RUN/timed"
```

`export-spec` 只取本地 HF 配置、Bridge recipe 与实际 overrides，不下载参数、不调用 `build_model()`、不初始化 process group。recipe 原始 MBS/GBS 是 4/32，不是本合同的 1/1；检查的是**覆盖后的值**。`generate` 不导入 torch/Bridge/TE，也不读 `pack.pt`。成本表必须显式传入 timed 模式。两种模式均输出同一语义的事件账本。

### 建模粒度：按语义算子计计算，按逻辑调用计通信

**首版采用固定粒度，不提供 layer / operator 切换开关。** Layer 是定位与汇总单位；attention、GDN、MLP 是展开规则；真正参与计时与回放的是**一次本地算子工作（或融合算子的一段本地工作）**和**一次逻辑 collective**。这里的「算子」按固定版本 Bridge/Core/TE 的执行语义定义，不等于 `nn.Module`、单条 `aten::` 记录或单个 CUDA kernel。

**一次 operator 调用不等于一个计算事件。** `Invocation` 标识模型中哪一次算子调用；`ComputeEvent` 记录该调用在某个阶段、单个 rank 上的一段本地工作；`CollectiveEvent` 单独记录该调用发起的一笔组内通信。读 `events.jsonl` 时，先按 `invocation_id` 找到同一次调用，再看 `op` 和 `phase` 区分各段工作。计算事件的 `implementation` 和 `rule_ref` 分别标明实现接口和源码依据。因此，统计 `kind=compute` 得到的是本地工作段数，不是框架 API 调用数或 GPU kernel 数。

图 2 以 Qwen3.5-9B VL SFT 的单 microbatch 前向为例（TP4、SP 关闭），从模型结构放大到一次 FFN 调用。实线表示数据或执行顺序，虚线表示放大；编号节点对应这次调用写出的回放行。

```mermaid
flowchart TD
    TXT["文本 token → 词嵌入"] --> IN["语言输入：S 个位置"]
    IMG["仅有图时：patch → 27 层 ViT → merger"] -->|写回视觉占位| IN
    IN --> D["语言 decoder：32 个 HF block = 64 个 Core position"]
    subgraph GROUP["主干每 4 个 block 为一组，共 8 组；图示第一组（从 0 编号）"]
        G0["block 0：GDN → FFN"] --> G1["block 1：GDN → FFN"]
        G1 --> G2["block 2：GDN → FFN"]
        G2 --> A["block 3 / pos 6：全注意力（causal GQA）"]
        A --> F["block 3 / pos 7：FFN"]
    end
    D -.->|展开第一组| G0
    D --> N["主干 final norm"]
    N --> H["主 head / CE"]
    N --> M["MTP：移位词嵌入与主干输出 → eh_proj → 全注意力（causal GQA） → FFN → norm"]
    M --> MH["MTP head / CE"]
    F -.->|放大一次前向调用| C1
    subgraph ROWS["LLM backbone MLP 前向：主干 32 次；图示 pos 7，TP4 每 rank 宽度"]
        C1["① ComputeEvent · linear_fc1<br/>TELayerNormColumnParallelLinear：RMSNorm + GEMM，4096 → 6144"] --> C2["② ComputeEvent · bias_swiglu_impl<br/>SiLU(gate) × up，两片 3072 → 3072"]
        subgraph FC2["同一次 linear_fc2 Invocation"]
            C3["③ ComputeEvent · TERowParallelLinear<br/>本地 GEMM，3072 → 4096 部分和"] --> R4(["④ CollectiveEvent · TP AllReduce SUM<br/>归约宽度 4096 的部分和"])
        end
        C2 --> C3
        R4 --> C5["⑤ ComputeEvent · mlp_bda<br/>加回本次 MLP 输入，输出宽 4096"]
    end
```

**图 2：一次语言 FFN 前向生成四个 ComputeEvent 和一个 CollectiveEvent；其中③④属于同一次 FC2 调用，各写一行，不再为整个 FFN 写汇总行。**

**从图 2 的编号读到 workload 文件。** ③和④共享 `invocation_id`，但各有自己的 `event_id`，因此写成两条 `ReplayRow`。在 `timed` 的 `workload.txt` 中，③把 `CostEntry.ns` 写进前向计算槽，通信为 `NONE 0`；④的计算为 `0`，前向通信为 `ALLREDUCE 8388608`（`S=1024`）。`rows.csv` 通过 `event_id` 和 `row_index` 标出各自的物理行，并保留文本无法表达的 TP 组、dtype 和 SUM/MAX 等语义。

不同变体只屏蔽槽值，不删除行：无成本表的 `comm-only` 模式保留③，在文本里写 `0` 表示不回放计算，而非实测耗时为零；`compute-only.txt` 则保留④但把通信写为 `NONE 0`。反向行按后端逆向扫描的需要排列，文件行号不等于事件执行序号，一事件一行的关系不变。

主头与 MTP 两条边表示共享上游，不表示两头并发。第④行的逻辑大小在 `S=1024` 时是 `1024 × 1 × 4096 × 2 B = 8 MiB`；若 FC2 的观测时间已经包含这笔通信，就不能用作第③行的计算成本。反向另走 backward 规则：列并行 FC1 的 dgrad 归约归 FC1 backward，不是把图中五行倒放一遍。纯 `view` 不单独写行；实际物化的拷贝必须在所属计算边界计入一次。

**同一次 FC1 调用，前反向的拆分不同。** 图 2 的①把 RMSNorm 和列并行投影合记为一个 `fwd` 计算事件；反向在同一 `invocation_id` 下依次记录线性 `dgrad` 计算、输入梯度的 TP SUM、线性 `wgrad` 计算、`pre_norm` 的 `joint_bwd` 计算。这样可以分别给本地工作绑定成本，也不会把归约时间算进 GEMM。这里的 `joint_bwd` 只指归一化反向，不是整个 FC1 的反向。

**实现规则的判据：** 从框架调用向内看，遇到 collective 必须切开；没有通信边界的融合计算按一个明确命名的成本键保留，不再为其内部数学步骤单列耗时。每个事件保留所属调用、position、阶段和源码依据，可向上汇总为 attention/MLP 或 layer 统计，汇总结果不再进入 workload。`rows.csv` 按 `event_id` 对应回放行；`comm-only` 把计算槽归零，而不改变所采用的建模粒度。

### 放大两个语言 mixer：同一 TP 边界，不同 operator

图 3 分别展开图 2 中 block 0 的 GDN 和 block 3 的全注意力（causal GQA），两者不是并行分支。节点标的是训练前向的框架调用接口，不是 CUDA kernel 名。`×2` 表示同一个接口分别处理 Q、K，两次调用独立记账。覆盖整个因果前缀是注意力范围；GQA 指 16 个 Q 头共享 4 个 KV 头，每组 4 个 Q 头。

```mermaid
flowchart TD
    subgraph G["GDN / pos 0；主干共 24 次"]
        G1["in_proj：TELayerNormColumnParallelLinear → Q,K,V,z,β,α"] --> G2["fused_streamed_pre_gated_delta_rule：因果卷积、Q/K 归一化、门参数"]
        G2 --> G3["gated_delta_rule：FLA chunk_gated_delta_rule，按段更新状态"]
        G3 --> G4["_apply_gated_norm：归一化与 SiLU 门"]
        G4 --> G5["out_proj：TERowParallelLinear 本地投影"]
        G5 --> G6(["allreduce：TP SUM"])
        G6 --> G7["self_attn_bda：残差加"]
    end
    subgraph A["全注意力（causal GQA） / pos 6；主干 8 次，MTP 另 1 次"]
        A1["linear_qkv：TELayerNormColumnParallelLinear → Q,gate,K,V"] --> A2["q_layernorm / k_layernorm：TE RMSNorm ×2"]
        A2 --> A3["apply_rotary_pos_emb_absolute ×2：部分 mRoPE"]
        A3 --> A4["core_attention：TEDotProductAttention → TE DotProductAttention.forward"]
        A4 --> A5["_apply_output_gate：乘 sigmoid 门"]
        A5 --> A6["linear_proj：TERowParallelLinear 本地投影"]
        A6 --> A7(["allreduce：TP SUM"])
        A7 --> A8["self_attn_bda：残差加"]
    end
```

**图 3：GDN 用分段状态更新混合 token，causal GQA 用点积注意力混合 token；两者的行并行输出投影都需要一次 TP AllReduce。**

图示 GDN 采用 recipe 请求的融合预处理及 FLA 路径；`_apply_gated_norm` 依开关选 `fused_gated_norm` 或 `out_norm` 加逐元素门控，不叠算。全注意力（causal GQA）将 causal score、softmax 和 PV 作为一次 DPA 调用标定，`auto` 不指定某个 kernel。两种 mixer 的列并行输入投影都在 **backward 的 dgrad** 另发 TP 归约，不在图内。实现对照：[本地 GatedDeltaNet](../../../../Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/ssm/gated_delta_net/gdn.py)、[本地 Qwen3VLSelfAttention](../../../../Megatron-Bridge/src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/attention.py)。

### ViT 是模型的一部分：按 pack 启用，而非固定开销

图 4 按前向调用顺序展开视觉分支。入口是实际图像网格，不是语言序列长度。方框可以包含多个计算事件；行并行投影的本地 GEMM 与 TP 归约仍分两行写。

```mermaid
flowchart TD
    P{"image_grid_thw 非空？"} -->|否| T["仅词嵌入 → 语言 decoder"]
    P -->|是| E["Qwen3VLVisionPatchEmbed：torch.nn.Conv3d"]
    E --> POS["视觉位置编码及网格分段"]
    POS --> VA
    subgraph V["视觉 block ×27；hidden=1152"]
        VA["linear_qkv：TE LayerNormLinear；1152 → 864 本地 QKV"] --> VR["对 Q、K 应用视觉 RoPE"]
        VR --> VD["core_attention：TE DotProductAttention；按视觉网格分段，无 causal mask"]
        VD --> VP["linear_proj：TERowParallelLinear 本地 GEMM，288 → 1152 部分和"]
        VP --> AR1(["TP AllReduce：SUM"])
        AR1 --> VO["self_attn_bda：加回 attention 输入"]
        VO --> VF1["linear_fc1：TE LayerNormLinear；LayerNorm + GEMM，1152 → 1076"]
        VF1 --> VG["activation_func：F.gelu，approximate=tanh；宽度仍为 1076"]
        VG --> VF2["linear_fc2：TERowParallelLinear 本地 GEMM，1076 → 1152 部分和"]
        VF2 --> AR2(["TP AllReduce：SUM"])
        AR2 --> VM["mlp_bda：加回视觉 MLP 输入"]
    end
    VM --> MER["merger.patch_norm：TENorm，宽度 1152"]
    MER --> M4["view：4 个 patch 拼成 4608；仅形状变换"]
    M4 --> MF1["linear_fc1：TEColumnParallelLinear，4608 → 1152 本地分片"]
    MF1 --> MG["nn.functional.gelu"]
    MG --> MF2["linear_fc2：TERowParallelLinear，1152 → 4096 部分和"]
    MF2 --> AR3(["TP AllReduce：SUM"])
    AR3 --> I["combined_embeddings 按 vision_mask 写回 → 语言 decoder"]
```

**图 4：含图 pack 执行一次 patch 嵌入、27 个视觉 block 和一次 merger，再将视觉特征写回已有占位；纯文本 pack 跳过视觉分支。**

视觉 MLP 不用语言 SwiGLU，视觉 attention 不用语言 sigmoid 输出门。全量 SFT 未冻结视觉塔和 merger，有图时还要沿写回边传播梯度、计入 ViT/merger 的 backward。以 Geometry3K-1K 为例，3636 个 patch 进入视觉塔，合并成 909 个视觉 token 写回已有占位；语言长度仍为 1024。GSM8K-1K 无图，两阶段均不产生非空 ViT/merger 事件。实现对照：[本地视觉组装及写回](../../../../Megatron-Bridge/src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/model.py)、[patch 与 merger 接口](Qwen3.5-9B-SFT-Transformer层调用链.md)。

### MTP：怎样用主干状态再预测一个 token？

主头用位置 `t` 的主干状态预测 `x[t+1]`。训练时，单层 MTP 再给它真实的 `x[t+1]` 的词嵌入，辅助目标是 `x[t+2]`。图 5 展开图 2 中的 MTP 分支；token、标签和监督 mask 的移位都受 pack 内样本边界约束，不把下一题的开头当作本题目标。

```mermaid
flowchart TD
    subgraph INPUT["对齐两路输入；H = 4096，TP = 4"]
        X["input_ids：按段左移一位"] --> E["共享 embedding 再查一次词表分片"]
        E --> ER(["TP AllReduce SUM：合并 embedding"])
        ER --> EN["enorm：归一化移位词嵌入"]
        H["主干输出 h_t"] --> HN["hnorm：归一化主干状态"]
        EN --> CAT["torch.cat：沿最后一维拼成 8192"]
        HN --> CAT
    end
    CAT --> EH["eh_proj：列并行本地投影，8192 → 1024"]
    EH --> AG(["TP AllGather：拼回 4096"])
    AG --> AT["MTP 专属全注意力（causal GQA）：按图 3 展开"]
    AT --> FF["MTP 专属 FFN：按图 2 展开"]
    FF --> FN["final_layernorm → 共享 output_layer：输出本地词表 logits"]
    FN --> CE["native fused CE：本地最大值"]
    CE --> MX(["TP AllReduce MAX：T 个 FP32"])
    MX --> ST["本地目标 logit 与指数和：拼接两组统计量"]
    ST --> SU(["TP AllReduce SUM：2T 个 FP32"])
    SU --> LOSS["逐位置 CE × 移位 mask → 归一化 → MTPLossAutoScaler.apply"]
    FN --> MET["训练指标：_vocab_parallel_argmax，不参与反向"]
    MET --> AV(["TP AllGather：每位置的本地最大值"])
    AV --> AI(["TP AllGather：每位置的本地 argmax 索引"])
```

**图 5：单层 MTP 将移位词嵌入与主干状态投影为一个新状态，再经自己的 GQA 和 FFN 调用共享词表头；辅助损失和训练指标触发不同的 TP 通信。**

箭头表示数据依赖，不表示两个 logits 分支并发。`T` 是送入 CE 的位置数，不是有效监督数。生成 workload 时，图 5 的 GQA 和 FFN 各自发出完整的计算与归约事件，不能只引用主干已有行。反向时 `eh_proj` 输出 gather 的梯度按分片切回；列并行投影还要对宽 `2H` 的输入梯度单独归约。辅助损失梯度与主损失梯度汇回共享上游，主干不再执行第二次 backward。实现对照：[本地 MTP 层与辅助损失](../../../../Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/transformer/multi_token_prediction.py)。

### 反向传播：哪些梯度沿模型返回，哪些留在本 rank？

同一份上游梯度在投影层要回答两个问题：输入该收到多少梯度（`dgrad`），本地权重分片该累积多少梯度（`wgrad`）？先看图 6 的整模路径，再看图 7 的一个 TP4 投影实例。箭头表示梯度依赖，不是 CUDA stream 的发起顺序；基线为 SP 关闭、DP=1、无重计算。

```mermaid
flowchart TD
    L["主 CE backward：本地词表 logits 梯度"] --> MH["主 output_layer backward：dgrad → TP SUM；本地 wgrad"]
    MH --> S["MTPLossAutoScaler.backward：透传主梯度，并为辅助 loss 提供缩放后的种子"]
    S --> J["共享主干状态：累加两路梯度"]
    S --> MC["MTP：mask / loss scaling → native CE backward → 共享 output_layer 的第二次反向调用"]
    MC --> M["MTP final_layernorm → FFN backward → causal GQA backward"]
    M --> EH["eh_proj：前向 gather 的反向为本地切片；GEMM dgrad → TP SUM，另算本地 wgrad"]
    EH --> SPL["cat backward：拆成两份 H 宽梯度"]
    SPL --> HN["hnorm backward"]
    HN --> J
    SPL --> EN["enorm backward → 移位 token 的本地 embedding 权重梯度"]
    J --> D["主干 final norm backward → 32 个 block 逆序；每块先 FFN，后 GQA 或 GDN"]
    D --> I["输入 embedding 梯度；有图时按写回 mask 分流"]
    I --> E["文本位置 → 本地 embedding 权重梯度"]
    I --> V["仅图像位置 → merger backward → 27 个 ViT block 逆序 → patch Conv3d 权重梯度"]
```

**图 6：主头和 MTP 分别产生梯度，在共享主干状态汇合后只反传一次 decoder；图像位置的梯度才进入视觉塔。**

MTP 的训练指标不参与求导。native CE 的 MAX/SUM、acceptance 的两次 AllGather 都不能从前向复制到反向。共享输出头与共享词嵌入按**调用**计算、按**参数**累加权重梯度；词 ID、标签、mask 不求梯度。

图 7 放大图 6 中一个语言 FFN。FC2 按输入列分片，每个 rank 能独立算出自己那片输入的梯度；FC1 按输出特征分片，每个 rank 对同一输入只算出部分贡献，因此要先求和，再通过 pre-norm 返回上游。

```mermaid
flowchart TD
    DY["上游 dY → mlp_bda backward（残差加）"] --> FC2["FC2 / TE Linear backward"]
    DY --> ADD["残差梯度相加 → 返回前一层"]
    FC2 --> W2["wgrad GEMM：累积本地 FC2 权重分片"]
    FC2 --> DX2["dgrad GEMM：本地宽 3072；不重做前向 AllReduce"]
    DX2 --> SW["SwiGLU backward：gate、up 两支梯度 → 本地宽 6144"]
    SW --> W1["FC1 wgrad GEMM：累积本地 FC1 权重分片"]
    SW --> DX1["FC1 dgrad GEMM：归一化输入的梯度部分和，宽 4096"]
    DX1 --> AR(["TP AllReduce SUM：合并四份 dgrad"])
    AR --> N["TE rmsnorm_bwd：输入梯度及 norm 权重梯度"]
    N --> ADD
```

**图 7：语言 FFN 的 FC1 在反向归约输入梯度，FC2 不重复前向归约；两次投影的权重梯度都是本地计算。**

**语言全注意力（causal GQA）。** 图 8 展开图 3 的 GQA 反向。读法与图 7 相同：箭头跟踪激活梯度；投影还计算本地 wgrad，但 wgrad 不传给上一层。门和 V 都绕过了部分算子，不能让四支梯度都走同一条链。

```mermaid
flowchart TD
    Y["上游 dY：self_attn_bda backward"] --> O["linear_proj backward：本地 dgrad / wgrad"]
    Y --> J["与残差直通梯度相加 → dX"]
    O --> G["_apply_output_gate backward：乘法与 sigmoid 导数"]
    G -->|dGate| P["按原 Q/gate/K/V 布局拼回投影梯度"]
    G -->|dContext| D["TE DotProductAttention backward：causal GQA"]
    D -->|dV| P
    D -->|dQ、dK| R["apply_rotary_pos_emb_absolute 反向：旋转维回传，其余维直通"]
    R --> N["q_layernorm / k_layernorm backward：各自的 RMSNorm"]
    N --> P
    P --> Q["linear_qkv：本地 dgrad GEMM / wgrad GEMM"]
    Q --> A(["TP AllReduce SUM：输入 dgrad 部分和"])
    A --> L["融合投影的 pre-RMSNorm backward"]
    L --> J
```

**图 8：GQA 的门梯度绕过 DPA，V 梯度绕过 mRoPE 与 Q/K norm；四支在 QKV 投影前汇合，列并行输入梯度才做 TP 归约。**

**语言 GDN。** 图 9 对应图 3 的融合预处理和 FLA chunk 路径。`z` 是输出门，不是 delta rule 的输入；图中按张量来源接回 `in_proj`，而不是把 GDN 替换成 attention backward。

```mermaid
flowchart TD
    Y["上游 dY：self_attn_bda backward"] --> O["out_proj backward：本地 dgrad / wgrad"]
    Y --> J["与残差直通梯度相加 → dX"]
    O --> N["_apply_gated_norm backward：norm 与 SiLU 门求导"]
    N -->|dz| P["按 qkvzba 原布局重组输入投影梯度"]
    N -->|状态更新输出的梯度| F["FLA chunk_gated_delta_rule backward"]
    F -->|dQ、dK、dV、dg、dβ| C["fused_streamed_pre_gated_delta_rule backward：Q/K 归一化、门参数、因果卷积"]
    C -->|投影分量梯度| P
    C --> W["累积卷积权重、A_log、dt_bias 等参数梯度"]
    P --> I["in_proj：本地 dgrad GEMM / wgrad GEMM"]
    I --> A(["TP AllReduce SUM：输入 dgrad 部分和"])
    A --> L["融合投影的 pre-RMSNorm backward"]
    L --> J
```

**图 9：GDN 的状态更新梯度经过 delta rule 和预处理反向，输出门梯度则直接回到输入投影；卷积和门参数的梯度不沿残差边传播。**

**视觉塔（ViT）。** 图 10 只适用于有图且视觉塔、merger 可训练的 pack。沿梯度先经过 merger，再逆序经过 27 个视觉块，最后到 patch 嵌入。图中每个列并行投影的 dgrad 归约是独立通信行；每个行并行投影只展开本地反向计算，不重发它的前向归约。

```mermaid
flowchart TD
    I["视觉写回 backward：按 vision_mask 取视觉位置梯度"] --> M2
    subgraph MER["merger backward：每个 pack 一次"]
        M2["linear_fc2 backward → GELU backward → linear_fc1 backward"] --> MA(["TP AllReduce SUM：拼接宽 4608 的 dgrad"])
        MA --> MN["view backward：拆回四个 patch → patch_norm backward"]
    end
    MN --> MY
    subgraph BLOCK["一个视觉 block 的反向；从第 27 块到第 1 块重复"]
        MY["mlp_bda backward"] --> F["linear_fc2 backward → GELU(tanh 近似) backward → linear_fc1 两个本地 GEMM"]
        F --> FA(["TP AllReduce SUM：MLP dgrad，宽 1152"])
        FA --> FN["pre-MLP LayerNorm backward"]
        MY -->|残差直通| MJ["MLP 输入梯度相加"]
        FN --> MJ
        MJ --> AY["self_attn_bda backward"]
        AY --> O["linear_proj backward → TE DPA backward：按网格分段，无 causal mask"]
        O -->|dQ、dK| R["视觉 RoPE backward"]
        O -->|dV| Q["合并 Q/K/V 梯度 → linear_qkv 两个本地 GEMM"]
        R --> Q
        Q --> QA(["TP AllReduce SUM：QKV dgrad，宽 1152"])
        QA --> AN["pre-attention LayerNorm backward"]
        AY -->|残差直通| AJ["视觉块输入梯度相加"]
        AN --> AJ
    end
    AJ -->|第 1 块完成后| E["回传到位置嵌入与 patch 分支；Conv3d backward 累积 patch 投影参数梯度"]
```

**图 10：视觉 merger 先把梯度拆回 patch；随后每个视觉块依次反传 GELU MLP 和非因果 attention，各有一笔列并行输入梯度归约，两条残差均独立回加。**

**编码边界。** 图 7 的本地 dgrad、wgrad 分别进入 `ig`、`wg`；TP 归约单列在 `ig`，不能塞进 `wg`。以 BF16、1024 个位置计，FC1 的 dgrad 消息是 8 MiB；图 6 的 `eh_proj` 对 `2H` 宽输入归约，为 16 MiB。容器 TE 的 `module/layernorm_linear.py` 在 `general_gemm` 后异步发起 `allreduce(dgrad, …)`，并有独立 wgrad GEMM 和 `tex.rmsnorm_bwd`；图 7 没有把可能的重叠当成额外耗时。不可分的融合反向记一次 `joint_bwd`，不为补齐两个槽虚构独立计时。

## 3. 类的定义、职责与所有权

下列是拟新增类型的完整边界。值对象不可变；`TensorShape` 等形状描述只存整数、枚举和引用，不分配张量。`generate`、读写 JSON/CSV、逐字段比较均为普通函数，不为每层套一套 manager、factory 或子类。

### 3.1 数据类（`spec.py`、`events.py`）

从模型规格追到回放行，哪些字段描述形状，哪些标识一次调用？表 2 给出各数据类的字段与不变量。

| 类型 | 定义（核心字段） | 不变量与消费者 |
|---|---|---|
| `ModelSpec` | `schema_version, rule_version, revisions, recipe, overrides_digest, text, vision, mtp, execution`。`text/vision/mtp` 分别保存维度、顺序、spec 类名和分支开关；`execution` 保存并行、精度、批量与调度选项 | 可独立序列化。记录真实生效的实现选择和未决的 `auto`，不序列化 Python callable。`MockedQwen35` 与 `NoPipelineSchedule` 共读，不反推训练默认值 |
| `PackShape` | `from_manifest(path) -> PackShape`；`case, manifest_digest, layout, physical_tokens, segment_lengths, cu_q, cu_kv, cu_q_padded, cu_kv_padded, supervised_tokens, grids, patch_count, visual_tokens` | 从 manifest 读出或由已约定的 pack 合同规范化，保留逻辑与物理边界；为语言、GDN、MTP 和 ViT 提供不同视图。不是只传一个 `seq_len` |
| `TensorShape` | `dims, dtype, layout, shard_axis`；`numel`, `itemsize` 为派生值 | `dims` 始终指**每 rank 实际参与该调用**的形状；全宽需显式分片，不得重复除 TP。视图不等于实际 kernel |
| `Invocation` | `id, rule, inputs, outputs, predecessors, parameter_key, attrs` | 一次语义调用。ID 由 microbatch、模块路径、调用编号构成，稳定且唯一；输入/输出用带形状的值 ID 连接。两次调用可有相同 `parameter_key`，不能合并事件 |
| `ComputeEvent` | `id, invocation_id, phase, op, inputs, outputs, implementation, work, rule_ref` | `phase ∈ {fwd,dgrad,wgrad,joint_bwd}`；`work` 是本地 GEMM 的 M/N/K、分段、网格或元素数等，不是时间。只给有工作的操作发事件；纯 reshape 用形状变换表示 |
| `CollectiveEvent` | `id, invocation_id, phase, seq, op, group, ranks, reduction, input, output, rule_ref` | 表示一次组调用；`seq` 在运行序中单调唯一。`logical_bytes=max(input.numel,output.numel)*itemsize`；无 `compute_ns`，不携带 NCCL 时间 |
| `CostEntry` | `key, ns, source, device, software, method, reference` | 对应一个**计算**边界、一个本地 shape 签名和一个阶段；`source` 为 `microbench` 或 `estimate`。测量需带配置/统计口径，估算需带公式版本和参数；二者不可混标 |
| `ReplayRow` | `index, name, slot, event_id, compute_ns, op, logical_bytes` | 物理文件顺序，`slot ∈ {fwd,ig,wg}`。首版每个逻辑事件一行，只激活一个槽，其他槽置空；不复用事件 ID 作 kernel ID |

**表 2：数据类将模型规格、调用实例、计算与通信事件、成本及回放行分开，使每行都能追溯到一次调用。**

### 3.2 行为类与入口函数

表 3 明确各组件之间传递什么，以及谁负责调度、计时和编码。

| 组件（建议文件） | 接口 | 它负责什么；明确不负责什么 |
|---|---|---|
| `BridgeSpecExporter`（`export_spec.py`） | `export(recipe, hf_config, overrides) -> ModelSpec` | 在固定 revision 上解析配置、最终 pattern 和子模块身份（含 VL override 与 MTP spec），生成可哈希快照。按支持表校验；不构造模型或运行 forward |
| `MockedQwen35`（`model.py`） | `calls(spec, pack) -> list[Invocation]`；`expand(call, direction) -> list[ComputeEvent \| CollectiveEvent]`（编号由调度统一分配） | 按模型源码构造**调用实例**和边，分派到 `gdn`、`attention`、`ffn`、`vision`、`embedding`、`mtp`、`head_loss` 规则函数；每条规则有各自的 F/B 配方。拥有模型与融合语义，不拥有时间、磁盘或全局调度 |
| `TPRules`（`tp.py`） | `row_linear(...)`、`column_linear(..., gather_output)`、`vocab_embedding(...)`、`collective(op, reduction, input, output, phase)` | 被规则函数调用；根据本地/复制张量、梯度需求及并行方式，在精确边界插入计算与通信。验证 dtype、整除、group 及输入/输出尺寸。只允许基线 TP，不负责跨层排序 |
| `NoPipelineSchedule`（`schedule.py`） | `plan(model, spec, pack) -> ordered events` | 对照 Core `forward_backward_no_pipelining` 的单 microbatch 语义，编排 F/B 与 loss 种子、维护就绪依赖、分配事件 ID 和 `seq`。不执行 Core 调度（它需要真实张量和 autograd），不实现 PP |
| `CostTable`（`cost.py`） | `load(path)`；`bind(compute_events) -> {event_id: CostEntry}` | 仅在 timed 模式加载。精确匹配 `op,phase,local_shape,layout,dtype,implementation,shape_features,device,software`；同键冲突、缺项或后端未决且无匹配的已标定策略即报错。**不得**通过改事件数或拆融合事件来匹配已有表项 |
| `SimAIRowCodec`（共享 `tools/qwen35_codec.py`） | `arrange(events, costs, mode) -> rows`（结构入口适配）；`encode(rows, variant) -> str`；`decode(text) -> slots_in_execution_order` | 封装固定 header、12 列、槽和反向行序。只将现有 `text/decode` 中的格式公共部分抽出；trace 路径保留 `encode_events/verify` 的时间线与 kernel 所有权检查，结构入口另核对 `event_id`。格式层不能依赖 `capture.json` 或假造时间线 |
| `generate`（`__main__.py`，函数） | `generate(spec_path, manifest_path, mode, cost_path, out_dir)` | 读入、校验、调度、按模式绑定成本、编码、回读对账、发布产物。只协调上述组件；不解析某个 GDN 的内部形状 |

**表 3：模型规则负责展开调用，调度器负责排序，成本表和编码器分别补充耗时与生成回放行。**

`rule_ref` 为固定版本源码的「文件、符号、分支」；同一版本的规则和 spec 使用同一 `rule_version`。新 Bridge/Core 修订或 spec 类替换必须重新对照、增加规则版本，不能只比较 `hidden_size` 就假定兼容。

## 4. 从 provider 到一次 F/B：具体推导规则

**读取配置。** 当前 [recipe 别名](../../../../Megatron-Bridge/src/megatron/bridge/recipes/qwen_vl/qwen35_vl.py#L40) 指向[本地 9B SFT 配置](../../../../Megatron-Bridge/src/megatron/bridge/recipes/qwen_vl/h100/qwen35_vl.py#L769)。该路径走 `AutoBridge.get_model_config()`，不是调用旧 `Qwen35VLModelProvider.provide()`。先取 builder-backed 配置，施加 recipe 和用户覆盖，再按[本地 VL builder](../../../../Megatron-Bridge/src/megatron/bridge/models/qwen_vl/qwen35_vl_builder.py) 的配置准备步骤 finalize 副本，读取 [pattern](../../../../Megatron-Bridge/src/megatron/bridge/models/qwen/modeling_qwen35/hybrid.py) 与 [VL stack spec](../../../../Megatron-Bridge/src/megatron/bridge/models/qwen_vl/modeling_qwen35/hybrid_model.py#L92)。在实例化 `model_class` 前停止。原始 `hybrid_layer_pattern` 仅有主干；finalize 后 `/` 后面是 MTP，不能再拼一次 `mtp_hybrid_override_pattern`。导出 padded vocab、heads/groups/head dim、FFN 与 GDN 各分量宽度、ViT/merger 参数、权重共享/冻结、融合/CE/MTP/metrics 配置。不能只从 HF `architectures` 字符串选择规则。

**读入 pack。** 核对 `input_ids` 等物理 shape 与有效 `seq_length`；Q/KV 前缀从 0 开始、长度与段数相容，逻辑差分等于各段 `Lᵢ`，每段物理跨度不小于逻辑跨度，物理终点与 pack 布局相符。区分 token 数、监督数、patch 数和合并后视觉 token 数；若 manifest 中并存派生量须复算相等。非空视觉要求网格数等于图数、空间维可按 merger 分组。`ΣLᵢ²` 是 attention 形状特征，不是通用耗时公式；投影用实际物理 token 数，GDN 用它的分段/layout。MTP 按段移位、不跨样本。输入已包含视觉占位，写回后**不要把视觉 token 再加到 S**。

表 4 按实际调用位置说明如何选择张量形状、计算边界及对应的 TP 通信。

| 调用与所有者 | 展开边界和形状依据 | 反向、通信或防错点 |
|---|---|---|
| ViT / merger（`vision`） | 有图才走 patch Conv3d、位置处理、27 个视觉块、merger。块内是非 causal attention、LayerNorm、GELU MLP，hidden=1152、FFN=4304；merger 将 4 个位置拼成 4608 再投到语言宽度 | F/B 用视觉的 TP 投影规则；patch/ViT 用合并前网格，merger 的线性层用合并后位置。不复用文本 SwiGLU 或假设每张图独立启动整塔；按实际合批与视觉分段 |
| embedding / 视觉写回 | Bridge 先计算非空视觉分支，再查主词嵌入，将 merger 输出写到视觉占位，构造/消费相应 mRoPE 位置，再进 decoder | vocab 分片 embedding 的前向部分结果做 TP SUM；写回反向按位置路由到视觉与语言两条边。词嵌入查表与输出头 GEMM 不共享同一规则 |
| `G`：24 个 GDN | pre-norm + 列并行 in_proj（本地 3088）；卷积/门准备、分段 chunk delta rule、gated norm、行并行 out_proj、残差。预处理融合/非融合二选一 | 无 DPA。out_proj 前向归约，in_proj 输入梯度归约；CP=1 不为布局辅助函数虚构 AllToAll |
| `*`：8 个全注意力（causal GQA） | pre-norm + Q/gate/K/V 合投影（本地 2560），Q/K norm、部分 mRoPE、按段 causal DPA、sigmoid 输出门、o_proj 和残差 | 不把 QK、softmax、PV 的数学步骤当成三个实测 kernel。输出行并行、输入列并行；本地 Q/gate 各 4 头、K/V 各 1 头，head dim=256 |
| `-`：32 个 FFN | pre-norm + FC1，`4096→6144`（本地 gate/up）；SwiGLU 得 3072；FC2 从本地 3072 投到残差宽 4096；残差 | FC2 的 FWD 与 FC1 的 dgrad 归约分开。权重梯度是本地计算，DP=1 不出现 DP wgrad AR，也不等于无需算 wgrad |
| decoder 尾与 MTP | 包含 final norm；依本地 [HybridModel.forward](../../../../Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/models/hybrid/hybrid_model.py) 与 [MTP 实现](../../../../Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/transformer/multi_token_prediction.py) 先走 MTP：移位 token 再查 embedding（不复用视觉合成结果），双输入归一化、拼接、`eh_proj`、1 个全注意力（causal GQA）和 1 个 FFN、尾 norm；MTP head/CE 接入主干后再走主 head/CE | `eh_proj` 的输入宽 `2H`，显式描述列分片输出与前向 gather、反向切分及 `2H` dgrad 归约，不能套用普通不 gather 的 QKV 规则。两次 head 有不同调用 ID；MTP loss 梯度注入与主损失在共享上游汇合，不重复运行 decoder backward |
| 两个 head/loss 与模型内指标 | 输出投影用 padded vocab 的本地分片。本地训练配置为 native fused；按 [CE 实现](../../../../Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/ops/loss/fused_cross_entropy.py) 的 `T` 个 logits 位置先做 FP32 MAX(`T`)，再对拼接统计量做 FP32 SUM(`2T`)；mask 单独应用 | native CE 不返回 argmax。训练态 MTP acceptance 的 [`_vocab_parallel_argmax`](../../../../Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/transformer/multi_token_prediction.py#L788) 另发两次 TP AllGather，依次收集每位置本地最大值（logits dtype）和索引（int64），单 rank 均输入 `T` 个、完整输出 `4T` 个；不是整词表 gather，主 CE 不复制这两笔。反向保留本地 CE 梯度、head dgrad 与 wgrad |

**表 4：Qwen3.5-9B 的视觉塔、语言主干和 MTP 使用不同的展开规则，通信类型与大小由具体调用决定。**

**调度次序。** `calls` 在源 forward 调用点记录数据边和发起次序，包括函数式调用；反向由 loss 种子沿梯度边就绪触发。每个节点在所有下游梯度抵达后只执行一次；每次执行走自己的 backward 规则，允许在 dgrad 和 wgrad 之间发 TP collective。并列就绪时使用版本化的稳定顺序（无额外约束时按逆 forward 调用编号）；同一 TP communicator 上可由源码确定的发起次序是硬约束。该线性化是**结构假设，不是 PyTorch 多流实测次序**；若与同配置 trace 的 collective 顺序不符则对账失败，不能先排序 trace 使之通过。不能表示 F/B 交错或跨通信的融合边界时拒绝编码。[本地 Core 调度](../../../../Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/pipeline_parallel/schedules.py#L736)不是层级 backward 的实现来源；后者来自对应 TP 映射、TE/autograd 或函数的 backward。

**对账窗口区别。** 本地 [`FrozenRun.run_step`](../../../simai_measure/frozen_step.py) 从 Core `forward_step` 入口计至 `backward_step` 返回，含 Bridge `get_batch` 和调度器 token 累加，比本设计的模型边界宽。对账必须将窗口内、模型外的事件按调用点单列并保留数量/耗时，仅在共同边界内逐笔比较；无法归因的差异不得静默过滤。不要把模型串行总时长与该窗口的墙钟直接当成同一个量。

## 5. 从一个 FFN 到文件中的一行

以 `decoder.pos07.fc2`、物理 S=1024、B=1、TP4 为例。输入 `[1024,1,3072]`，本地权重 `[4096,3072]`。本地 GEMM 产生 `[1024,1,4096]` 部分和后，四 rank 对同形 BF16 张量做一次 SUM。`TPRules` 发一个计算事件及一个独立的 TP AR 事件，后者 `input_numel=output_numel=4194304`，`logical_bytes=8388608`。**四 rank 共一条通信记录，而非四行或 32 MiB。** 只示一条通信数据行（不含 header/行数）：

```text
mb0_pos07_fc2_ar -1 0 ALLREDUCE 8388608 0 NONE 0 0 NONE 0 0
```

反向先消费 FC2 的输出梯度，计算它的本地输入/权重梯度；SwiGLU backward 后，**FC1** 列并行输入投影的 dgrad 才发同大小 TP AR。两者的 `invocation_id`、阶段、事件序号均不同。首版主干仅这类行并行输出与列并行输入就各有 `24+8+32=64` 笔；它不是整步通信总数，不能乘层数代替事件账。

**编码契约。** 使用现有 `HYBRID_TRANSFORMER_FWD_IN_BCKWD` TP4 header，第二行是回放行数，随后是 `name -1 fwd_ns fwd_op fwd_bytes ig_ns ig_op ig_bytes wg_ns wg_op wg_bytes 0`。末列不是 optimizer 时间。对 [Workload 调度器](../../astra-sim-alibabacloud/astra-sim/workload/Workload.cc) 的投影为：

- 先取执行顺序的全部 forward 行，再接**逆序**的全部 backward 行。解码时正扫 FWD、逆扫每行 IG/WG，必须恢复原事件顺序。`dgrad→ig`、`wgrad→wg`；不可分且不跨通信边界的 `joint_bwd→ig` 一次，账本仍标 `joint_bwd`。WG 不编码 TP 通信。
- AR 输入输出元素数相等；AG 的完整输出为本地输入 × TP，RS 的完整输入为本地输出 × TP。输入输出 dtype 相同。写逻辑 bytes，不乘 ring 系数，不写每链路流量。MAX/SUM 等属性保留在账本，文本仅表示 `ALLREDUCE`。小消息额外记录事件后端的 FWD `effective_bytes=max(4096,logical_bytes)`，不回写逻辑大小。
- 模拟计算是整数 **ns**，报告显示 **µs**；不把 API 发起、NCCL 时长、主机等待或多流重叠并入计算成本。`NONE` 当且仅当通信大小为 0；ns/bytes 须落在后端可表示范围内。既不造依赖列，也不把 serial F/B 报成 optimizer step。

## 6. 产物、失败与可复现性

表 5 区分可交给模拟器的文本与用于追溯、对账的文件。

| 产物 | 合同 |
|---|---|
| `model_spec.json` | 一次导出，多次生成。记录 schema/rule 版本、Bridge/Core revision、HF 配置摘要、有效 overrides 和各语义子模块，不引用本机权重路径作为模型标识 |
| `events.jsonl` | 每事件一条，按逻辑执行顺序；包含上述事件字段、source=`structural`、输入/输出 shape、调用路径、阶段；计算可为 `ns=null`。不得填写伪造的 `kernel_id`、`launch_ns` 或观测 rank/step |
| `rows.csv` | `row_index,name,event_id,invocation_id,phase,slot,seq,op,group,ranks,reduction,dtype,input_numel,output_numel,logical_bytes,effective_bytes,compute_ns,cost_source`。同一运行各变体行号一致；无成本时 `compute_ns` 留空，不能解释为已知零成本 |
| `comm-only.txt` | 两种模式均生成。只保留通信，所有计算槽为 0；为保留行映射，投影后为空的计算行仍保留。这不是完整步时间 |
| `compute-only.txt`、`workload.txt` | **仅 timed 且所有计算事件覆盖**。前者清除所有通信；后者保留模型计算与通信。`auto` 可按固定环境下测得的“自动选择策略”匹配，但不能拿另一后端的 kernel 数据填补 |
| `generation.json` | 模式、scope、数据来源、所有输入/规则/输出摘要（不对自身做递归哈希）、计算覆盖率、调用/通信分项、串行化与大小调整、对账状态；生成通过不等于真机对账通过。无真机对照标 `trace_validation=not_run` |

**表 5：事件账本和通信 workload 不依赖计算成本；只有计算成本覆盖完整时才发布带计算时间的回放文本。**

**失败策略。** 发现未知 pattern/spec/分支、不可整除的 TP 形状、manifest 边界或网格不一致、拓扑不支持、timed 成本缺失或回读不一致，退出非零。诊断给出输入文件、字段或 `invocation_id`、规则、期望/实际值；成本缺失按唯一 key 汇总列全。输出至临时目录，全部通过后一次发布到新的目标目录；已有目录不覆盖，失败不留下可被误用的半份 workload。不把 `timed` 静默降级为 `comm-only`。

## 7. 验收：分别证明生成、回放和预测

表 6 列出每项验收需要的独立证据，区分「文件可回放」和「时间预测有效」。

| 门槛 | 验证方法 | 通过判据 |
|---|---|---|
| 离线生成与配置 | 在无 torch/GPU 的环境，对同一 spec 与两份 1K manifest 生成两次；将 SP 改为 true、pattern 混入 `E`、关 MTP 或损坏 `cu_seqlens` 做负例 | 支持输入无训练依赖、事件与文本逐字节相同；负例定位字段并拒绝，不生成误导文件 |
| 模型与形状 | 对照[层调用链](Qwen3.5-9B-SFT-Transformer层调用链.md)及[历史 profiler](Qwen3.5-9B-SFT-profiler实测.md)的适用部分；分别断言主干、MTP、共享 head 和视觉分支 | 主干 24/8/32；MTP 另增 1 attention、1 FFN；两次 embedding/head 分立。GSM8K-1K：0 图、无非空 ViT；Geometry3K-1K：2 图、3636 patches、909 视觉 token、27 个视觉块，语言物理长度仍 1024。历史 512 trace 不能用作 1K 全步金标准 |
| 规则与回读 | 以 FFN 的 FWD/dgrad 两笔 8 MiB、融合 CE 的 FP32 MAX/SUM、MTP gather 以及视觉 merger 为独立算例；故意对调两笔同大小事件、重复 joint、把 WG 写成 TP 通信 | 比较有序的 `(event_id, phase, slot, op, bytes)` 及旁表语义，而非只比总量。所有变体回读与其投影相同，漏项、错序、双计均失败 |
| 独立 trace 对账 | 对相同 config、pack、版本及 F/B 窗口，取已过四 rank 一致性检查的逻辑调用；以调用路径/次序、phase、group/ranks、op/reduction、dtype、输入/输出 numel 和 bytes 对齐。实测 kernel 可多对一归属逻辑计算边界 | 每个逻辑 collective 一对一匹配，无漏报/多报；报告首个差异及上下游。观测不足标“未验证”而非通过。真实执行在这里是**独立验收**，不是生成的输入 |
| 成本与双后端 | 删一个成本 key 测拒绝；以已知 ns 的计算行做时钟探针，两后端对同一份文件回放；网络参数用独立 collective 微基准，计算成本用独立算子微基准，另留未参与标定的 shape/pack | `1,000,000 ns → 1000 µs`、分槽计算总量在报告舍入内一致；分别报告 compute-only、comm-only、完整模型 F/B 与对应实测的差异。只有留出 case 满足事先约定的误差目标才声称时间预测有效 |
| 老入口不回归 | 在已有实测样例上，比较提取共用 codec 前后的文本和实测校验结果 | 三种文本字节一致；错误采集仍因原条件失败，结构账本不能通过实测 `check` 冒充 M1 |

**表 6：验收分别核对模型结构、逐笔通信和时间预测；通信顺序或字节数不符时，总耗时接近也不能判定通过。**

### 7.1 现有检查能复用，但不能充当模型真值

假设生成器把 FC2 前向的 8 MiB 归约错放在 FC1 前向。12 列文本仍合法，通信次数与总 bytes 不变，两个后端也可能都跑完。**只有独立知道“哪次调用、哪个阶段应该发这一笔”的测试才能发现错误。** 因此不以“现有 SimAI 测试全绿”作为新入口的放行条件，也不重写网络模拟器的单测。

- **复用格式与后端检查。** [`qwen35_workload.py`](../../tools/qwen35_workload.py) 的 `decode/verify/check_backend` 针对实测账、文件投影、计算槽和单位；[时钟探针](../../../runs/q35-t1-20261126T085905Z/gate/summary.json)与 [AG/RS payload 探针](../../../runs/q35-t1-20261126T085905Z/gate/payload/summary.json)验证后端解释。它们不知道 provider 应有几个 GDN、一次 MTP head 是否丢失，不能证明模型规则正确。
- **新增结构验收。** 将 `export-spec`、`plan` 和 `generate` 的可观察输出与三种独立依据比较：本地 Bridge/Core 配置和已运行模型的回执、人工可复算的算子切片、冻结 pack 的实测逻辑通信账。不能调用被测 `TPRules` 生成期望 bytes，不能把 `decode(encode(events)) == events` 当作唯一正确性证明。
- **单独判断耗时。** [两个 1K case 的历史报告](../../../runs/q35-t1-20261126T085905Z/comparison.md)中八份诊断投影都通过计算槽守恒，但两后端都低估 F/B，网络留出验证也未通过。该报告是有效的反例，不是新生成器的通过结果。

### 7.2 CPU 必测：固定输入、独立预期、可诊断的失败

建议在 SimAI 内新增 `tests/qwen35_mock/`，测试生产接口而非类的私有方法。表 7 给出拟建测试文件、最小输入和必须捕获的错误；文件名为实施约定，不表示测试已经存在。

| 拟建文件 / 测试对象 | 输入与独立预期 | 故障注入或反例 |
|---|---|---|
| `test_spec_pack.py`：规格与形状 | 读取冻结 9B spec 与两个 1K manifest，核对主干 pattern 和单独的 MTP 段；折算物理 token、每段长度、视觉网格及 merger 输入。另用两份总长相同、分段不同的合法 pack：投影通信 bytes 不变，GQA 的分段成本键必须变 | 重复追加 `/*-`、不支持的 PP/SP、物理边界短于逻辑边界、空间网格不能合并，分别拒绝并指出字段；只丢一个内部边界、总长不变也应检测 |
| `test_language_rules.py`：一次 GDN/GQA/FFN 的 F/B | 在真实 9B spec 的计划中按调用取切片，独立断言本地投影宽度 3088/2560/6144；按图 7–9 核对工作种类、Q/K 分支、z 门、残差汇合。每个 mixer/FFN 的行并行输出在 FWD 发 AR，列并行输入在 dgrad 发 AR；分片 wgrad 有本地工作，无 TP AR | 用 DPA 替换 GDN；将主干 GQA 按普通 MHA 分片；交换 FC1/FC2 归约归属；删除一支梯度但保持相同通信总量 |
| `test_mtp_schedule.py`：共享调用和梯度汇合 | 用完整单 microbatch，主/MTP 两次 embedding、两次输出投影各有不同调用 ID；MTP 独立 `*-`。检查移位使用逐段边界，`eh_proj` 前向 AG 的输入/输出宽 1024/4096、反向 AR 宽 8192；检查 CE 与指标的独立签名。依图 6，两路梯度就绪后主干反向一次，指标无反向 | 按共享参数去重掉一次 head；跨段 roll；复制 acceptance AG 到反向；把主干反传两遍。只检查 `num_layers=64` 无法发现这些错误 |
| `test_vision_rules.py`：条件分支与图 10 | 纯文本时 ViT、merger、视觉写回的非空计算及对应反向均缺席；有图时 patch/merger 各一次、ViT block 27 次，合并前后分别用 3636/909 个位置。检查 block 前向两个行并行 AR，反向两个列并行 AR；语言输入仍是 1024 个位置 | 以 909 代替 3636 算 ViT bytes；把 merger 放进 27 层循环；复用文本 SwiGLU；把视觉 token 再加到语言长度 |
| `test_codec_cost.py`：12 列文件及成本 | 手写一个小账：含 FWD 小消息、两笔不同次序的反向 TP 通信、独立 wgrad 和一个 `joint_bwd`，附人为指定且互异的整数 ns。直接给出期望物理行与 FWD 正扫/反向逆扫的执行序，不用生产 `decode` 造答案。分别读三种文本与 `rows.csv`；逐槽核对 ns、bytes 和旁表语义 | 反向双重反转；WG 放 TP；融合段双计；把 FWD 的 4 KiB 提升写进逻辑 bytes；µs 当 ns；MAX/SUM 在旁表丢失。缺成本、重复成本键、设备/实现不匹配都不得发布 timed 文件 |
| `test_generate_cli.py`：用户实际拿到的产物 | 在无 torch/Bridge、无 GPU、无网络的 Python 环境，用同一 spec/manifest 在两个新临时目录调用 `generate`。比较事件、行映射和 workload 文本的哈希，检查 `comm-only` 下未知成本是 null/空而非“测得 0 ns”；检查 `generation.json` 标识来源与输入摘要 | 对已有目标目录放哨兵文件后再执行：非零退出、哨兵不变。timed 缺一个实际使用的 key：报出缺失 key，不残留半份结果，也不偷偷改为 comm-only |

**表 7：CPU 合同测试对准能改变使用者判断的错误，包括层数不变但通信错位、尺寸正确但归属错误、可运行却冒充计时结果。**

不要把整份 JSON 固定成一个大快照。事件 ID 要唯一、跨重复生成稳定；跨版本的正确性按调用路径、角色、阶段和语义字段比较。对内部并列就绪的纯计算不锁死任意遍历顺序；对同一个 TP 组的 collective 发起顺序则严格比较。若事件账本不暴露某项依赖或分段信息，在公开的 `calls/plan` 输出上测试，不通过解析生成器源码或数私有方法调用来补证据。

### 7.3 两个 1K pack：用真实通信检验结构预测

**固定基准，不依赖每次训练。** 来源为 [GSM8K 账本](../../../runs/q35-t1-20261126T085905Z/gsm8k-1024/replay/ledger-notes.md)与 [Geometry3K 账本](../../../runs/q35-t1-20261126T085905Z/geometry3k-1024/replay/ledger-notes.md)。首次建立 fixture 时，用与生成器相独立的提取器读取 `shape-collectives.csv`：按 `(case,rank,step=4,in_fb=1)` 分流，检查 `marker_seq` 不重复并按其恢复发起序（CSV 物理行不是调用顺序），与 `collectives.csv` 的同 rank 调用复核。四个 rank 分别比较后，只有签名一致才压成一份期望；绝不拼成四倍序列。保留 manifest、Bridge/Core SHA、规则适用配置、原 CSV 摘要和提取器版本。PR 只携带脱离 NAS 也能读取的小型签名 fixture，不提交 profiler 大文件、权重或时间列。

表 8 给出从上述 Kineto 账本 rank 0 第 4 步抽取的几个**精确锚点**，用于先定位哪个分支出错；锚点不能替代完整的逐序号比较。

| 对象 | 应测签名 / 次数 | 容易混淆的另一种结果 |
|---|---|---|
| 每个实测 F/B 窗口 | GSM8K 144 笔、Geometry3K 254 笔；新增 110 笔与 `27 × 4 + 2` 的视觉 block/merger 规则相符 | 错位、丢一笔再多一笔，可能仍有 144/254；计数不是通过条件 |
| 主/MTP native CE（两例均同） | 各头 1 笔 MAX FP32 4096 B、1 笔 SUM FP32 8192 B | 两个 `ALLREDUCE` 文本名完全一样，必须检查 reduction、dtype 和次序 |
| MTP 三笔前向 AG（两例均同） | 完整输出依次为 BF16 8388608 B（`eh_proj`）、BF16 8192 B（最大值）、int64 32768 B（索引）；`eh_proj` 反向另有 BF16 AR 16777216 B | 把 AG 的本地输入当输出会小四倍；后两笔是指标而非 vocab logits 全量收集 |
| Geometry3K 新增的 BF16 SUM AR | 109 笔为 8377344 B，1 笔为 7446528 B。前者既等于 `3636×1152×2` 又等于 `909×4608×2`；后者为 `909×4096×2` | **同 bytes 不能分辨 ViT 与 merger**，需用前反向阶段、调用位置和顺序归属 |

**表 8：两组冻结 pack 提供独立的通信尺寸和次数；视觉分支中相同字节数来自不同张量，必须保留调用证据。**

**比较器与失败报告。** 在共同的模型窗口内，按 communicator 和发起序逐笔比 `(F/B, group/ranks, op, reduction, dtype, input_numel, output_numel, logical_bytes)`；另比观测得到的调用路径与阶段。采集端有时只给 `model@1` 或 `joint_bwd`，不靠 bytes 猜细粒度调用或宣称实测区分了 dgrad/wgrad。对这些项保留粗粒度标签，以单算子测试验证细分；报告分别标记「通信签名已验证」和「调用归属未验证」。调度器、get_batch 等模型外事件列入排除清单，带原序号、原因和证据；不匹配的记录不得临时删掉。两边无法归因的差异没有放行资格。首个差异输出 case、rank/step、原 marker、期望/实际字段、相邻两笔调用、`event_id` 与回放行号；另列缺失、额外和不可比较项的数量。

**检验比较器本身。** 在 fixture 副本上分别删除一笔、交换不同签名的两笔、把 int64 索引改为 BF16。三种情况都必须失败并报对位置。若交换两笔签名完全相同且没有独立调用证据，比较器不能识别；禁止以“所有序号比较成功”冒充精确模块归属通过。fixture 更新只因模型/采集合同变化，由独立采集生成，附新旧差异和人工审阅；不得从生成器输出一键刷新期望值。

### 7.4 分层执行与放行条件

1. **每个 PR：** 运行受影响的 CPU 测试文件，合入生成器改动前运行 `tests/qwen35_mock/` 整组，含两份压缩签名对照。每个测试使用独立临时目录；不因没有 GPU、NAS 或 checkpoint 跳过 CPU 用例。结构、字节数、顺序、阶段投影均要求精确相等，不设百分比容差。
2. **改 provider、Core 版本或解析逻辑：** 在 `minimind-megatron-bridge` 中用 `/opt/venv/bin/python`、`HF_HUB_OFFLINE=1`、`CUDA_VISIBLE_DEVICES=` 对 `/data/hf/Qwen3.5-9B` 执行 `export-spec`，施加实际 SFT overrides，对比冻结的 `resolved_config.json`、各层角色、finalize 后主干/MTP 段和模块类型；检查无 checkpoint 读取、无分布式初始化。导出结果随后交给独立的无 torch 进程跑 `generate`，防止通过导入环境碰巧成功。版本不一致须重审 fixture，不能笼统更新 snapshot。
3. **改 codec、调度或发版：** 先让原 trace 入口在其自身准入条件下做回归：用旧版本留存的小型合格账本及三种基准文本，要求字节相同；再用不合格账本验证仍然拒绝，不拿四个诊断投影冒充合格采集。两个真实后端对同哈希的 TP4 小样分别运行 1 ms 纯计算、前向小 AR 和 AG 探针，再跑两个 pack 的可用变体；核对报告中各槽、执行签名及 ns→µs，按各后端显示精度允许最多半个末位单位。无完整成本表时只放行通信，不把没跑的 timed 用例算成功。
4. **声称能预测耗时之前：** 另行登记冻结设备、后端参数、独立拟合/留出尺寸、误差阈值与比较窗口；阈值必须在看留出结果前确定。对每个 case、每个后端分别报 `|预测−实测|/实测`，逐笔网络误差、算子成本误差与同窗口稳态 F/B 误差分列，不用跨 case 平均掩盖某一项失败。只有共同步/窗口门、成本全覆盖和留出门均通过才发布该配置的耗时结论；原运行的公共 rank/step 判据未通过，四个单 rank 诊断投影只支持相应结构/守恒检查，不给准确度背书。

每轮按门记录 `PASS`、`FAIL` 或 `NOT_RUN`（附原因），同时记录 `case, mode, backend, spec/manifest/fixture/workload SHA`。规则错误阻断结构产物发布；时钟、成本或留出失败阻断相应的 timed/预测声明，不抹去已独立通过的结构证据。上列是实现时的测试计划，本设计文档本身不代表任何新测试已经执行。

**交付顺序。** 先交付 spec 导出及只依赖形状的双分支 `comm-only` 与事件账，逐笔对账后才接入 timed 成本与双后端时钟验证。若以后要支持 PP、多 microbatch、SP 或重计算，先扩展调度和后端可表示性，再新增合同；更改 header 或按比例放大现有行数不构成支持。现有实测路径的验收口径见[四卡标定方案](Qwen3.5-9B-SimAI标定方案.md)。
