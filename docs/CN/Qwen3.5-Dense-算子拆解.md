# Qwen3.5 Dense：从图像 patch 到下一个 token 的算子拆解

本文沿两条线读同一个 **Qwen3.5-9B Dense 全参数图文 SFT**：先从实际 launcher 追到 Megatron-Core 的模块和反向调度，再在第 1–7 节把这些模块拆成单模型的逻辑算子。前者解释训练时调用谁，后者解释算什么；二者都不是实测 kernel trace。源码基线：Megatron-Bridge `c031e61d`，其锁定的 Megatron-LM `74f26597`。

## 源码导读 A：SFT demo 到底选了什么？

入口是 [`examples/models/qwen/qwen35_vl/slurm_sft.sh` 的 9B 分支](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/examples/models/qwen/qwen35_vl/slurm_sft.sh)，不是 `examples/megatron_mimo/` 的另一套 launcher。它传给训练程序的关键参数可约简为：

```bash
python scripts/training/run_recipe.py \
  --recipe qwen35_vl_9b_sft_config --step_func qwen3_vl_step \
  checkpoint.pretrained_checkpoint="$WORKSPACE/models/Qwen/Qwen3.5-9B" \
  dataset.source.dataset_name=cord_v2 model.seq_length=4096 dataset.seq_length=4096 \
  train.train_iters=500 train.global_batch_size=32 train.micro_batch_size=4
```

这是对分布式 launcher 内部命令的摘录，不是单进程启动命令。`recipes/qwen_vl/qwen35_vl.py` 将这个短名导入为 [H100 的 `qwen35_vl_9b_sft_4gpu_h100_bf16_config`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/recipes/qwen_vl/h100/qwen35_vl.py#L769-L869)。有三层配置不能混：

- **HF 配置决定模型结构**。recipe 调用 `AutoBridge.from_hf_pretrained("Qwen/Qwen3.5-9B").get_model_config()`；此时得到配置，不是在做模型前向。训练初始权重则由 `checkpoint.pretrained_checkpoint` 指定，不能用“能读取 HF config”证明已加载训练权重。
- **recipe 决定训练哪些分支**。语言、ViT 和视觉投影的 `freeze_*` 全为 `False`；`mtp_num_layers=1`、`mtp_loss_scaling_factor=0.1`。所以本 demo **不是**“32 块主干 + 普通 LM loss”就结束。默认 BF16 mixed、TP=4、PP=CP=1、SP 关闭，无 activation recompute，attention backend 为 `auto`。TE 是实现选择，不是某个具体 FlashAttention kernel 已执行的证据。
- **launcher 最后覆盖运行参数**。例如 recipe 的 `train_iters=300000` 被脚本改为 500。若实际 world size=4，则 DP=1，每个优化器 step 有 `32/(4×1)=8` 个 microbatch；若实际分配 8 卡且仍 TP=4，则 DP=2，对应 4 个 microbatch。不能从 recipe 函数名反推作业的实际 DP。

旧 `feature/minimind-support` 分支的 `docs/debug/qwen35-vl-800m-sft-smoke.md` 描述的是 **0.8B** 的 `qwen35_vl_800m_sft_smoke_config`：默认 mock 图文、TP=PP=1、GBS=MBS=1、序列长 256、两步。它适合定位 dataset → forward/backward → optimizer 是否贯通；它不是当前 9B CORD-v2 launcher，也不能验证 9B 的 TP 通信或耗时。

## 源码导读 B：Bridge 怎样把 HF 的“层”变成可构造的 Core 模块？

1. **注册**。[`Qwen35VLBridge`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/models/qwen_vl/qwen35_vl_bridge.py#L312-L397) 把 HF dense conditional-generation 类型、`model_type="qwen3_5"` 注册到目标 `Qwen35VLHybridModel`。`hf_config_to_model_config_kwargs()` 先以 `hf_config.text_config` 调用 **文本** `Qwen35Bridge`，再叠加 VL 字段，包括 `vision_config`、视觉 token ID、mRoPE 和 VL stack spec。9B 的 `tie_word_embeddings=False` 要从顶层取；错从 text config 取会改变词表头的权重共享。
2. **排层**。[`configure_qwen35_hybrid()`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/models/qwen/modeling_qwen35/hybrid.py) 把 32 个 HF block 编成 64 个 hybrid position，设置 `num_layers=len(pattern)`、`linear_attention_freq` 和 `mtp_hybrid_override_pattern="*-"`。注意 `hybrid_layer_pattern` 给的是**顺序**；`hybrid_stack_spec` 给的是**每种符号如何造对象**，两者缺一不可。
3. **映射参数而非执行算子**。`Qwen35VLBridge.mapping_registry()` 合并 dense LM、MTP、vision 三组映射。`qwen35_hybrid_mappings()` 把 HF 第 `i` 块的 mixer 映到 `language_model.decoder.layers.2i`，其 MLP 映到 `2i+1`（这里 `2i` 表示索引的算术值）。例如 **HF `layers.3` 是第一个全注意力块**：Q/K/V 指向 Core position 6 的融合 QKV；gate/up 指向 position 7 的 `mlp.linear_fc1`，down 指向 `linear_fc2`。因此在 Core position 6 下找不到该 HF 块的 FFN 是正常的。这个 registry 用于权重转换，不在每次 forward 时重排 checkpoint。
4. **造当前 rank 的 model**。`Qwen35VLModelConfig.builder` 指向 [`Qwen35VLModelBuilder.build_model()`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/models/qwen_vl/qwen35_vl_builder.py)。builder 检查视觉配置、拒绝普通 `transformer_layer_spec` 覆盖，准备 pipeline pattern，然后将 **TransformerConfig + hybrid stack spec + pattern + process groups + pre/post-process 标志** 传给 `Qwen35VLHybridModel`。在该 demo 的 PP=1 下，同一 pipeline stage 同时拥有输入和输出；这不意味着 TP rank 各有完整不分片的语言权重。
5. **外壳与主干分别继承**。[`Qwen35VLHybridModel`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/models/qwen_vl/modeling_qwen35/hybrid_model.py) 继承 Bridge 的 `Qwen3VLModel`，把 `language_model_class` 改为 `Qwen35VLHybridLanguageModel`。后者才继承 Core 的 `HybridModel`：把 spec、pattern 交给 `super().__init__`，再装入 VL 多轴 rotary。VL spec 从 text spec 派生，把全注意力层替换为 `Qwen35VLHybridAttentionLayer`、其 self-attention 替换为 `Qwen3VLSelfAttention`。因此“使用 `qwen3_vl_step`”表示共享 batch 契约，**不表示用 Qwen3 文本主干训练 Qwen3.5**。

## 源码导读 C：一个图文 microbatch 的真实调用边界

**训练循环 → 数据适配。** `scripts/training/run_recipe.py` 的 `load_forward_step()` 把 `qwen3_vl_step` 解析为可调用对象并传给 `run_config()`。Bridge `training/train.py` 选取 Core `get_forward_backward_func()`；此处 PP=1、无 VPP，对应 `pipeline_parallel/schedules.py::forward_backward_no_pipelining`。是 **schedule 针对 microbatch 调用 step**，不是 recipe 手写循环遍历 32 层。

**step → 多模态外壳。** [`qwen3_vl_step.forward_step → _forward_step_common`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/models/qwen_vl/qwen3_vl_step.py) 取 batch，将 `visual_inputs` 归一为模型参数，处理 tokens、位置、labels、loss mask，以及适用时的 packed sequence 参数，普通训练路径调用 `model(**forward_args)`。这里的 model 可被分布式/精度 wrapper 包装。step 返回 **输出张量和 loss 回调**，不是在此直接 `optimizer.step()`。

**像素 → 共享残差流。** 在 [Bridge 的 `Qwen3VLModel.forward`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/model.py#L744-L836) 中，非空视觉输入走 `self.vision_model(hidden_states=vision_data, grid_thw=vision_grid_thw)`。`vision_model.py::Qwen3VLVisionModel.forward` 实际调用 `patch_embed → decoder → merger`。再做 `self.language_model.embedding(...)`，调整布局，在 `combined_embeddings[vision_mask] = vision_embeds` 处替换占位位置，再转回 sequence-first；对应的是**索引写入**，不是 decoder cross-attention。最后调用 `self.language_model(decoder_input=combined_embeddings, position_ids=..., labels=..., loss_mask=..., packed_seq_params=...)`。检查输入时应对齐 **merger 输出行数与 mask 真值数**，而不是对齐原始像素 patch 数。

**共享残差流 → Core 各层。** `Qwen35VLHybridLanguageModel.forward → HybridModel.forward → self.decoder(...)`。这个 decoder 是 [`HybridStack`](https://github.com/NVIDIA/Megatron-LM/blob/74f26597/megatron/core/models/hybrid/hybrid_block.py)：构造时按 position 选择 spec 并 `build_module`，forward 时只遍历本 stage 的实例。以 9B 开头四个 HF 块为例，Core 执行 `G,MLP,G,MLP,G,MLP,Attention,MLP`。在 [Core 的 `hybrid_stack_spec`](https://github.com/NVIDIA/Megatron-LM/blob/74f26597/megatron/core/models/hybrid/hybrid_layer_specs.py) 中，三个位置类型对应三条不同的热路径：

- **G：`TransformerLayer.self_attention → GatedDeltaNet`**。[`gdn.py`](https://github.com/NVIDIA/Megatron-LM/blob/74f26597/megatron/core/ssm/gated_delta_net/gdn.py) 的 `forward_pre_attn_and_core_attn()` 先做一次 `self.in_proj(hidden_states)` 得 `qkvzba`，逻辑拆成 query/key/value/z/beta/alpha，并非对照 HF 写六次 GEMM。spec 给的输入模块是 `TELayerNormColumnParallelLinear`；后续 causal conv、Q/K L2 norm、chunk delta rule、gated norm、`TERowParallelLinear` 输出、残差。recipe 的 `_enable_gdn_conv_fusion` 在配置字段存在时开启 **pre-delta** 融合，不是把整个 GDN 融成一个 kernel；SFT 主路径也不是逐 token decode 的 `causal_conv1d_update`。
- **`*`：`Qwen35VLHybridAttentionLayer → Qwen3VLSelfAttention`**。继承的 spec 绑定 `TELayerNormColumnParallelLinear`（QKV）、`TEDotProductAttention`、`TERowParallelLinear`（输出），Bridge 再挂上 per-head Q/K norm 和多轴位置处理。以 HF 第 4 块为例，输出门与 Q 同投影、K/V 按 GQA 头数配置，attention 输出乘门后才走行并行输出投影。mask 是 causal；ViT 的非因果 attention 不是这个模块。
- **`-`：`MLPLayer → MLP`**。Core 用 `linear_fc1=TELayerNormColumnParallelLinear` 和 `linear_fc2=TERowParallelLinear`。一次 FC1 同时产生 gate/up 的本地分片，SwiGLU 后 FC2 投回残差宽度，再做残差加。用 HF 的三个逻辑矩阵解释权重是对的；若据此登记三次独立 TP collective 就错了。普通 TP、SP 关闭时，应重点核对 **行并行输出的归约**，而非假定每个 Linear 后都有归约。

**loss → backward → 参数更新。** 在 [`HybridModel`](https://github.com/NVIDIA/Megatron-LM/blob/74f26597/megatron/core/models/hybrid/hybrid_model.py) 的输出 stage，除主干 decoder、输出投影和有 labels 时的 token-level language-model loss 外，此 recipe 还启用 `self.mtp(...)` 的辅助预测路径（权重 0.1），不能把它算入前述 64 个主干位置，也不能漏掉它的梯度。step 的 masked next-token loss 回调以 loss mask 选择监督位置；视觉 token 可以不直接贡献目标 loss，但其 embedding 影响后续受监督 token，且 ViT 未冻结，因此视觉塔仍在反向图上。Core schedule 驱动反传/梯度累积；Bridge [`training/train.py`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/training/train.py#L992-L1016) 在 `forward_backward_func(...)` 返回后才调用 `optimizer.step()`。

**在 profiler 中如何证伪这条链？** 先固定一个含图 microbatch，记录 `grid_thw`、占位数和有效监督 token 数；再检查 `vision_model`、`language_model.decoder.layers.{0,1,6,7}`、`language_model.mtp` 的模块调用与输入输出布局。四个 decoder 位置应依次代表首个 GDN、首个 FFN、首个全注意力、其 FFN。把它们的模块区间与 TE/通信 kernel 对时，而不要从 kernel 名反推 HF 层号。最后分别核对主干、MTP、视觉反向和 optimizer 的时间。这里给出的是固定源码的调用关系及观测方法，未把旧版 0.8B 的 smoke 或其他硬件的 benchmark 当作 9B 实测。

## 1. Dense 指 FFN，不代表每层都是全注意力

这台模型可以拆成三部分：视觉塔把像素变成语言模型能读的向量；文本主干在 token 间传递信息；词表头把最后的隐藏向量变成 logits。**Dense** 的判据是每个文本 token 经过同一组 FFN 权重，不走专家选择。文本主干同时使用 Gated DeltaNet（下文简称 GDN）和全注意力，因此它既是 Dense，也是混合注意力模型。

表 1 给出各 Dense checkpoint 的尺度。不要从参数量名或 `hidden_size / heads` 反推 head dimension。

| 型号 | 文本块 | 残差宽度 H | FFN 中间宽度 I | 全注意力 Q/KV 头 | GDN K/V 头 | ViT 深度 × 宽度 | 输入/输出词表权重共享 |
|---|---:|---:|---:|---|---|---|---|
| 0.8B | 24 | 1024 | 3584 | 8/2 | 16/16 | 12 × 768 | 是 |
| 2B | 24 | 2048 | 6144 | 8/2 | 16/16 | 24 × 1024 | 是 |
| 4B | 32 | 2560 | 9216 | 16/4 | 16/32 | 24 × 1024 | 是 |
| **9B** | **32** | **4096** | **12288** | **16/4** | **16/32** | **27 × 1152** | **否** |
| 27B | 64 | 5120 | 17408 | 24/4 | 16/48 | 27 × 1152 | 否 |

**表 1：五个 Dense 型号的主干尺度不同，但全注意力 head dimension 均为 256，且每四个文本块中一个是全注意力块。**

## 2. 从输入到输出，哪些层实际执行？

记 `B` 为 batch 大小，`S` 为送入 decoder 的最终序列长度，`N=B×S`（无 padding 时），`P` 为单个视觉输入在 patch embedding 后、空间合并前的 token 数。写作 `a→b` 的线性层表示对每个 token 做 `[N,a] @ [a,b]`，不是指参数在 checkpoint 中的存储顺序。

1. **纯文本输入**：`input_ids → 词表 embedding lookup → [B,S,4096]`。不运行 ViT。
2. **含图像/视频**：在词表 lookup 之外运行一次对应的视觉编码路径，将视觉输出按 image/video placeholder mask 写入输入 embedding（等价于 masked scatter）。不是在每个 decoder 块额外做一次 cross-attention；视觉位置本身就在 decoder 序列里。
3. **文本主干（按 1 起算）**：第 **4、8、12、16、20、24、28、32** 块是全注意力；其余 **24 块**是 GDN。每块都有同一个结构模板：`Y = X + Mixer(RMSNorm(X))`，`Out = Y + SwiGLU_FFN(RMSNorm(Y))`。这里的“同一个”指算子结构，各块不共享权重。
4. **输出**：最后一次 RMSNorm，然后 `lm_head: 4096→248320`。9B 的输入 embedding 与输出矩阵不绑权重。训练时再做移位标签的交叉熵；只求 logits 的前向不含 loss，生成时可只投影需要的最后位置，也不必为整段前缀做采样。

**层数陷阱**：Megatron-Bridge 的 `qwen35_hybrid_pattern()` 将一个 HF decoder block 拆成“Mixer 位置 + FFN 位置”。9B 的 pattern 是 `G-G-G-*-` 重复 8 次：`G` 表示 GDN，`*` 表示全注意力，`-` 表示 dense MLP。**64 个 Core hybrid positions = 32 个 HF decoder blocks**，不是再跑 64 次完整 block。

## 3. 视觉塔：先在细网格上看，再压缩给语言模型

视觉侧的中间宽度和激活都不同于文本侧。表 2 以预处理后的 `grid_thw=(t,h,w)` 为准，`P=t×h×w`；`t` 已经是时间 patch 数，不是原始帧数。

| 阶段（9B） | 张量或主要算子 | 次数与边界 |
|---|---|---|
| Patch embedding | 按 RGB 时空 patch 排布；`Conv3d(3→1152, kernel=stride=(2,16,16), bias)`；展平为 `[P,1152]` | 每个视觉输入一次；时间 patch 处理不是 decoder 的算子 |
| 绝对位置与旋转位置 | 按空间网格插值学习到的绝对位置 embedding，并加到 patch 向量；从网格产生二维旋转位置的 cos/sin；计算分段长度 `cu_seqlens` | 绝对位置相加和 Q/K 旋转是两件事；分段阻止不同样本或时间网格不当串接 |
| ViT 自注意力 | `LayerNorm → QKV Linear 1152→3456 → reshape 为 16 头×72 → 对 Q/K 做视觉 RoPE → scaled QKᵀ → 分段非因果 softmax → AV → Linear 1152→1152 → 残差加` | 每视觉块一次，共 27 次；不是文本 GQA，也不使用文本 causal mask |
| ViT MLP | `LayerNorm → Linear 1152→4304 → GELU(tanh 近似) → Linear 4304→1152 → 残差加` | 每视觉块一次，共 27 次；没有 SwiGLU 的 gate/up 双支 |
| Patch merger | 对每个 patch 做 LayerNorm，按相邻 **2×2 空间位置**合并，`[P,1152] → [P/4,4608]`；`Linear 4608→4608 → GELU → Linear 4608→4096` | 编码后一次；9B 的 `deepstack_visual_indexes=[]`，无中间层 DeepStack 特征注入 |

**表 2：ViT 的 27 个块都在合并前的 P 个位置上执行，语言模型只接收合并后的 P/4 个视觉向量。**

例：若预处理后 `grid_thw=(1,14,14)`，ViT 处理 **196** 个 patch，merger 输出 **49** 个视觉向量。若序列原本已经展开成 49 个占位位置，scatter 只是替换这 49 个向量，不能再把 `S` 增加 49。视觉起止标记若存在，仍各自占文本序列位置。

## 4. 全注意力块：GQA、部分 RoPE 和输出门

9B 有 8 个这样的 mixer。其输入是 pre-norm 后的 `[B,S,4096]`。

1. **投影**：`q_proj: 4096→8192`，按头拆成 **Q 4096 + 输出门 4096**，不是 32 个 Q 头。`k_proj` 和 `v_proj` 各为 `4096→1024`。得到 Q `[B,16,S,256]` 和 K/V `[B,4,S,256]`；每 4 个 Q 头共享一个 KV 头。以上及输出投影不带 bias。
2. **归一化与位置**：对 Q、K 各自的最后 256 维做 per-head RMSNorm；V 不做。根据位置生成频率、cos、sin，并以 `rotate_half`、乘、加实现部分旋转。`partial_rotary_factor=0.25`，每头只转 **64 维**；多模态输入使用交错的时间、高、宽位置分量，纯文本按文本位置推进。不要把位置旋转计在 GDN 上。
3. **因果注意力**：逻辑上 `A=softmax(mask(QKᵀ / √256))`，再算 `A V`。训练/prefill 在序列内做因果注意力；增量 decode 只追加新 K/V，并让新 Q 读取历史。GQA 的分组读取不要求物理复制 K/V。FlashAttention 等实现也不要求将 `[B,16,S,S]` 完整写回显存。
4. **输出门与残差**：拼回 `[B,S,4096]`，逐元素乘 `sigmoid(gate)`，再 `o_proj: 4096→4096`，最后加回残差。这个 sigmoid 门既不是 FFN 的 SwiGLU，也不是 GDN 的衰减门。

## 5. Gated DeltaNet：无 S×S softmax，仍有大量计算

9B 有 24 个 GDN mixer。每个 token 更新一个按头分组的记忆矩阵，再从更新后的矩阵读出。表 3 列出一次前向的依赖顺序；将其替换成普通 attention 会同时算错投影、状态和序列复杂度。

| 步骤 | 9B 的具体算子与形状 |
|---|---|
| 输入投影 | 从 H=4096 投影 `in_proj_qkv→8192`，其中 Q/K 各 `16×128=2048`、V 为 `32×128=4096`；另有 `in_proj_z→4096`、`in_proj_b→32`、`in_proj_a→32`。z 是输出门，a、b 是每 token、每 value head 的标量 |
| 局部混合 | 仅 QKV 的 8192 通道做 **depthwise causal Conv1d**，kernel=4，随后 SiLU；split、reshape。增量推理需要近期卷积状态，z/a/b 不走这条卷积 |
| 头对齐和门值 | Q/K 沿头维向量做 L2 normalization（不是带权 RMSNorm）；每个 K/Q 头对应两个 V 头。`β=sigmoid(b)`；`g=−exp(A_log)·softplus(a+dt_bias)`，实际衰减系数为 `exp(g)`；Q 还乘 `1/√128` |
| Delta 状态读写 | 每个 V 头有 `[128,128]` 的 K×V 状态，先衰减旧状态，再用 K 读出预测的 V，用真实 V 与预测的差更新状态，最后用 Q 读出结果。不做 causal softmax、不维护全长 K/V cache |
| 输出 | 逐 value head 对 128 维读出做 gated RMSNorm：先归一化并缩放，再乘 `SiLU(z)`；合并为 4096，`out_proj: 4096→4096`，加回残差 |

**表 3：GDN 分别用卷积处理短程、矩阵状态累计历史、z 门过滤读出；三者不能互相替代。**

用单个 value head 看递推最清楚。令 `M` 为上一时刻状态，`k,v,q` 为当前向量（q 已缩放）：

```text
D     = exp(g) * M                 # 衰减
error = beta * (v - kᵀ D)          # 从旧记忆读出，与当前 v 比较
M_new = D + outer(k, error)        # 秩一修正
y     = qᵀ M_new                   # 从新记忆读出
```

这是**语义等价**的单步描述，不意味着训练时要发射 S 次 Python 循环或 S 个独立 kernel。prefill/训练可分块并行计算 chunked delta rule；单 token decode 可走 recurrent update。每层每个样本的循环状态逻辑上为 `[32,128,128]`，不随历史长度增长；训练中间激活、分块工作区和卷积状态不包含在这个数字里。

## 6. 两类文本块都要付的成本：RMSNorm、SwiGLU、残差

- **RMSNorm**：平方 → 末维均值 → 加 ε → `rsqrt` → 输入乘逆 RMS → 逐通道缩放。主干 ε 为 `1e-6`；HF 的文本 `Qwen3_5RMSNorm` 用 `1+weight` 的零中心参数化。它不减均值，不要与 ViT 的 LayerNorm 混用，也不要把这套参数化直接套给 GDN gated norm。
- **Dense SwiGLU**：`u = X W_up`、`v = X W_gate`，两路均为 `4096→12288`；`m = SiLU(v) ⊙ u`；`m W_down: 12288→4096`，然后残差加。逻辑上是三次线性投影；实现可融合 gate/up 得到宽 **24576** 的 FC1，以及融合 SiLU 与乘法。每个 token 都执行，无 router、top-k、expert dispatch 或 EP AllToAll。
- **主干计数**：32 个块意味着 **32 个 FFN、64 次块级 pre-norm、64 次子层残差加**，最后再做一次文本 RMSNorm。以上不含 per-head Q/K norm、GDN gated norm、ViT、输出头或 MTP。
- **可选 MTP（多 token 预测）**：9B 配置声明 `mtp_num_hidden_layers=1`，不等于主干第 33 块始终参与推理。启用相应训练路径时，将错位的下一位置 token embedding 与主干 hidden 分别归一化、拼接、线性投影回 H，再经辅助 attention + dense FFN、最终 norm 和词表预测/辅助 loss。Bridge 对 dense MTP 使用独立 `*-` pattern；做普通自回归前向基线不应自动计入。

## 7. 从算子清单生成 SimAI workload：三个检查点

1. **先选执行路径**。纯文本 prefill 的主干计数必须是 `24 GDN + 8 full attention + 32 FFN`；图文 prefill 在此前增加 ViT、merger，并使用含视觉 token 的 `S`。带 cache 的 decode 读取前缀状态，不逐 token 重跑视觉塔或整个前缀。训练还要加入反向：Linear 的 dX/dW GEMM、归一化与门控反向、attention/GDN/卷积反向；不能把 forward 乘固定倍数当作实测。
2. **compute 与通信分开**。张量维度描述的是数学层，不自动指定 collective。典型无 sequence parallel 的 TP 配置会在行并行输出投影后归约 `[B,S,H]`，而列并行 QKV/FC1 不等于每投影一次就做一次 AllReduce。SP、CP、PP、词表并行和 DP 梯度同步都应按实际策略另列；Dense 没有 MoE 流量。视觉塔的并行策略也不能照搬文本层。
3. **分析单位不是 kernel 次数**。norm、bias、激活、layout 转换或 residual 可以融合，view 不一定复制，FlashAttention 和 chunk GDN 都改变中间张量的物化。先以模块和真实 shape 做 workload；再用指定软件版本、精度、并行配置与输入尺寸的 profile 标定耗时。本文未测吞吐、延迟或显存峰值。

## 核对入口

- 官方 checkpoint 配置：[0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)、[2B](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json)、[4B](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json)、[9B](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json)、[27B](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/config.json)。以 `text_config`、`vision_config`、`tie_word_embeddings` 为准。
- [Transformers 参考实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)：`Qwen3_5VisionPatchMerger`、`Qwen3_5VisionBlock`、`Qwen3_5Attention`、`Qwen3_5GatedDeltaNet`、`Qwen3_5MLP`。递推可对照 `torch_recurrent_gated_delta_rule`，它解释语义而不是规定优化内核。
- Megatron-Bridge `c031e61d`：[文本 hybrid pattern 与映射](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d82dafbe4655a2e2d7e742b88f7e81c3a/src/megatron/bridge/models/qwen/modeling_qwen35/hybrid.py)、[多模态 builder](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d82dafbe4655a2e2d7e742b88f7e81c3a/src/megatron/bridge/models/qwen_vl/qwen35_vl_builder.py)。
