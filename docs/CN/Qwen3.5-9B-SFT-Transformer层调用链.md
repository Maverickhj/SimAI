# Qwen3.5-9B SFT：从 Bridge 的 LayerSpec 走到 PyTorch、TE 和 FLA

本文只追踪**层如何构造、一次训练前向实际调用哪个接口**。基线是 [Bridge `c031e61d` 的 9B SFT recipe](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/recipes/qwen_vl/h100/qwen35_vl.py#L769-L869)、Megatron-LM `74f26597`、开发容器 `/opt/venv` 中的 Transformer Engine（下称 TE）`2.16.0+b9d690e0`。这是源码分派分析，不是一次 GPU trace。下文区分三件事：**配置指定的 ModuleSpec、模块 forward 调用的 API、运行时从多个实现里选的 kernel**。尤其不能因为数学上写了 QKᵀ 就断言执行了 `torch.matmul`。

## 1. 哪个类真正执行这一层？

`examples/models/qwen/qwen35_vl/slurm_sft.sh` 的 `9B` 分支选择 `qwen35_vl_9b_sft_config` 和 `qwen3_vl_step`。这里 `step` 负责整理 batch 并调用 `model(**forward_args)`，不是层的定义。recipe 设置 BF16、TP=4、PP=CP=1、SP 关闭、`transformer_impl="transformer_engine"`、`attention_backend="auto"`，并请求 GDN pre-delta fusion。所有下文的分片宽度都按这个 TP=4 计算。

- **排层**：[Bridge `qwen35_hybrid_pattern` / `qwen35_hybrid_stack_spec`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/models/qwen/modeling_qwen35/hybrid.py) 将 9B 编成 `G-G-G-*-` 重复 8 次。`G` 是一段 GDN，`*` 是一段全注意力，`-` 是一段 FFN。源码先复制 Core 的 `hybrid_stack_spec`，再修改对应子模块，并为全注意力 Q/K 注入 `TESpecProvider().layer_norm(for_qk=True)`。
- **覆盖 VL 行为**：[Bridge `qwen35_vl_hybrid_stack_spec`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/models/qwen_vl/modeling_qwen35/hybrid_model.py#L88-L143) 将 `attention_layer.module` 改成 `Qwen35VLHybridAttentionLayer`，把其 `submodules.self_attention.module` 改成 `Qwen3VLSelfAttention`。改的是 attention 外壳和位置处理；并没有扔掉从 Core spec 继承的 `linear_qkv`、`core_attention`、`linear_proj`。
- **实例化**：[Bridge `Qwen35VLModelBuilder.build_model`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/models/qwen_vl/qwen35_vl_builder.py) 将 config、解析后的 stack spec、pattern 和 process groups 交给 `Qwen35VLHybridModel`；其语言子模块 `Qwen35VLHybridLanguageModel` 继承 Core `HybridModel`。后者的 `self.decoder` 是 [Core `HybridStack`](https://github.com/NVIDIA/Megatron-LM/blob/74f26597/megatron/core/models/hybrid/hybrid_block.py)，按 pattern 用 `build_module` 构造当前 stage 的各 position，forward 再逐个调用。**读定义看 [hybrid_layer_specs.py](https://github.com/NVIDIA/Megatron-LM/blob/74f26597/megatron/core/models/hybrid/hybrid_layer_specs.py#L146-L385)，读执行不能只看这个文件。**

因此可选三个位置作对照：`language_model.decoder.layers[0]` 是 GDN，`[6]` 是第一个全注意力，`[7]` 是紧跟它的 FFN。32 个模型块对应 64 个 Core positions，不能把每个 position 都当作完整的 attention + MLP。下文 `S,B,H` 分别为序列长、微批大小、残差宽度，`H=4096`；默认按未打包 sequence-first `[S,B,H]` 叙述。

## 2. 全注意力：`layers[6]` 从 qkv_proj 到 residual

入口是 [Bridge `Qwen3VLSelfAttention.forward`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/attention.py#L145-L341)，**不是**把 Core `SelfAttention.forward` 原样跑一遍。它复用了 Core 的 QKV 投影/拆头方法和输出门，但自己安排绝对位置 RoPE 和 DPA 调用。表 1 沿真实调用顺序展开。

| 模型结构 | forward 调用点 | 最终接口与 9B 形状 |
|---|---|---|
| 输入 RMSNorm + qkv_proj | `self.get_query_key_value_tensors(..., output_gate=True)` → [Core `SelfAttention.get_query_key_value_tensors`](https://github.com/NVIDIA/Megatron-LM/blob/74f26597/megatron/core/transformer/attention.py#L2083-L2228) → `apply_module(self.linear_qkv)(hidden_states)` | `TELayerNormColumnParallelLinear` 继承 `transformer_engine.pytorch.LayerNormLinear`，`normalization="RMSNorm"`。一次列并行投影同时产生 **Q、gate、K、V**。全宽 `4096+4096+1024+1024=10240`；每 rank `[S,B,2560]`。没有额外独立的一次 gate GEMM |
| 拆头、Q/K norm | `mixed_qkv.view(...)` → `SplitAlongDim` 或 `torch.split(..., dim=3)` → `reshape`；`apply_module(self.q_layernorm)(query)`，K 同理 | 按 query group 拆，不是随便平分四份。每 rank Q/gate 各 4 头，K/V 各 1 头，每头 256；`TENorm` 在此 RMSNorm 配置下构造 `te.pytorch.RMSNorm`，对 Q、K 各自最后 256 维归一化，不作用于 V |
| 部分 mRoPE | Bridge 对 Q、K 分别调用 [`apply_rotary_pos_emb_absolute`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/rope.py#L511-L585) | 每头转 64 维，剩余 192 维透传。`apply_rope_fusion` 且布局等条件满足时调用 `fused_apply_rotary_pos_emb(t, freqs, interleaved=...)`；普通未融合路径使用 `_apply_rotary_pos_emb_bshd`。打包时还要区分绝对位置和各段边界 |
| **QK score、causal mask、softmax、PV** | `self.core_attention(query,key,value,core_attention_mask,attn_mask_type=...,attention_bias=...,packed_seq_params=...)` | Core `TEDotProductAttention` → `te.pytorch.DotProductAttention.forward`。每个 Q 头数学上算 `QKᵀ/16`、causal softmax、`P @ V`；**四步共用一个 DPA API 边界**。逻辑 score 每 rank `[B,4,S,S]`，不代表一定分配此张量 |
| 输出门 | Core `Attention._apply_output_gate(core_attn_out,gate)` | `gate.contiguous().view(*x.shape)`；`x * torch.sigmoid(gate.float())`；再 `.to(x_dtype)`。这个门在 DPA **之后**，不是 softmax 的一部分 |
| o_proj、残差 | `output,bias=self.linear_proj(core_attn_out)`；外层 `TransformerLayer` 调用 `self_attn_bda(...)` | `TERowParallelLinear` → `te.pytorch.Linear`，每 rank 输入 1024，投到 4096，再对 TP 部分和归约。输出的 `(tensor,bias)` 传给 residual 路径；`bias` 可以为 `None` |

**表 1：全注意力有两个 TE 投影边界和一个 DPA 边界；QK score 不是第四个 Linear。**

### QK score 到底在哪里做乘法？

在容器的 `transformer_engine/pytorch/attention/dot_product_attention/dot_product_attention.py`，`DotProductAttention.forward` 有 `self.flash_attention(...)`、`self.fused_attention(...)`、`self.unfused_attention(...)` 三条调用。**auto 不是一个确定的 kernel 名**。若选择前两条，查 FlashAttention 或 cuDNN fused attention 的调用，不应期待 profiler 中必然出现两次独立 `aten::bmm`。

若选择 **unfused、无 attention bias**，同目录 `backends.py::UnfusedDotProductAttention.forward` 则可直接找到：

```python
# 摘录实参关系；省略布局恢复与可选分支
scores = torch.baddbmm(buffer, q.transpose(0, 1), k.transpose(0, 1).transpose(1, 2),
                       beta=0.0, alpha=scale)
probs = self.scale_mask_softmax(...)  # FusedScaleMaskSoftmax，包含 mask/softmax 的调度
context = torch.bmm(attention_probs, value_layer.transpose(0, 1))
```

`beta=0` 表示不累加旧 buffer；`alpha=scale` 在 score GEMM 中应用缩放。中间还有布局处理与按配置执行的 attention dropout。这里的 **unfused 是指整个 DPA 未融合**，并不排除内部 scale/mask/softmax 使用融合算子。

## 3. Dense FFN：`layers[7]` 从 linear_fc1 到 linear_fc2

Core spec 的 `mlp_layer.module=MLPLayer`，子模块为 `MLP.as_mlp_submodule`，绑定 FC1 为 `TELayerNormColumnParallelLinear`、FC2 为 `TERowParallelLinear`。具体计算见 [Core `mlp.py`](https://github.com/NVIDIA/Megatron-LM/blob/74f26597/megatron/core/transformer/mlp.py#L277-L399)。输入是 attention **加过残差**后的 `[S,B,4096]`，不是 QKV 张量。

1. **FC1**：`intermediate_parallel, bias_parallel = apply_module(self.linear_fc1)(hidden_states)`。TE `LayerNormLinear` 做 pre-MLP RMSNorm 与列并行投影。全模型 `4096→24576`，TP=4 每 rank 输出 `[S,B,6144]`，包含本地 gate 和 up 各 3072。这里的“融合”指同一个 module 接口；容器 TE 的 `module/layernorm_linear.py` 内部可分别看到 `apply_normalization(...)` 和 `general_gemm(...)`，不能据此算作单一 GPU kernel。
2. **SwiGLU**：9B VL 配置使用 SiLU、`gated_linear_unit=True`、`bias_activation_fusion=True`。在 Core 普通 dense MLP 路径，`MLP` 调 [`bias_swiglu_impl(intermediate_parallel,bias_parallel,...)`](https://github.com/NVIDIA/Megatron-LM/blob/74f26597/megatron/core/fusions/fused_bias_swiglu.py#L474-L540)。名字带 bias 并不表示该模型有偏置。无 bias 且满足 CUDA/Triton、无 tanh clamp 条件时走 `TritonSwiGLUFunction.apply`；否则无 bias 分支是 `SwiGLUFunction.apply`。参考计算 `a,b=torch.chunk(y,2,-1); F.silu(a)*b`。输出 `[S,B,3072]`，这一逐元素门控没有 TP collective。不能把它记成 `te.pytorch.Linear` 或 attention 的 sigmoid 门。
3. **FC2**：`apply_module(self.linear_fc2)(intermediate_parallel)` → `TERowParallelLinear` → `te.pytorch.Linear`。每 rank 用本地 3072 个输入特征算 `[S,B,4096]` 的部分和；普通行并行、SP 关闭时归约得到完整输出。TE `module/linear.py` 中有 `general_gemm(...)` 和对应条件下的 `allreduce(out,tp_group)`。
4. **残差更新**：[Core `TransformerLayer`](https://github.com/NVIDIA/Megatron-LM/blob/74f26597/megatron/core/transformer/transformer_layer.py) 的 MLP BDA 调用 `self.mlp_bda(training,bias_dropout_fusion)(output_with_bias,residual,hidden_dropout)`。`get_bias_dropout_add` 从训练/推理、融合/非融合分支选实现；[`fused_bias_dropout.py`](https://github.com/NVIDIA/Megatron-LM/blob/74f26597/megatron/core/fusions/fused_bias_dropout.py) 定义 bias、`torch.nn.functional.dropout` 与 residual add 的语义。概率为零时不要虚构随机 dropout 成本。

一个简单的核算：TP=4、BF16、`S=4096,B=4` 时，FC2 输出逻辑张量为 `4096×4×4096×2 = 128 MiB`。这是归约张量大小，**不是每条链路的流量**。FC1 输出宽度更大，但它按列留在各 rank，不意味着前向要额外 AllGather 整个 24576 宽张量。

## 4. GDN：`layers[0]` 的“QKV”不是 softmax attention

Core 把 `gdn_layer.submodules.self_attention.module` 绑定为 [`GatedDeltaNet`](https://github.com/NVIDIA/Megatron-LM/blob/74f26597/megatron/core/ssm/gated_delta_net/gdn.py)。虽然成员名是 `self_attention`，此处没有 `te.pytorch.DotProductAttention`、causal softmax 或 `P @ V`。表 2 按其训练方法 `forward_pre_attn_and_core_attn()` 展开。

| 结构 | 实际调用与边界 |
|---|---|
| pre-norm + 输入投影 | `qkvzba,_=self.in_proj(hidden_states)` → `TELayerNormColumnParallelLinear` → TE `LayerNormLinear`。Q/K/V/z/beta/alpha 全宽分别为 `2048/2048/4096/4096/32/32`，合计 12352；每 rank 得 3088。`a2a_cp_to_hp` 是 CP 布局辅助函数，当前 CP=1，不能因此登记跨 rank 的 CP AllToAll |
| 局部卷积与门值准备 | recipe 请求 fusion，Core `_fused_streamed_pre_gated_delta_rule` 调 `fused_streamed_pre_gated_delta_rule(qkvzba,conv1d_weight,conv1d_bias,A_log,dt_bias,...)`。对 QKV 做 kernel=4 的逐通道因果卷积和激活，准备 Q/K L2 norm 以及门值；z 不做卷积。参照未融合 `_compute_gates`：`g=-A_log.exp()*F.softplus(alpha.float()+dt_bias)`，`beta=beta.float().sigmoid()`。关闭该 fusion 时，普通分支调用 `causal_conv1d(...,activation=...)`；确定性分支可见 `F.conv1d(...,groups=...)` 后裁切和激活，不应把两条分支都记入同一次前向 |
| delta rule | `self.gated_delta_rule(q=...,k=...,v=...,g=...,beta=...,initial_state=None,output_final_state=False,use_qk_l2norm_in_kernel=False,cu_seqlens=...)`。Q/K 已在上游处理。Core 配置默认 `gdn_kernel_backend="fla"`，对应 `fla.ops.gated_delta_rule.chunk_gated_delta_rule`；显式 `torch` 改走 `torch_chunk_gated_delta_rule`，显式 `transformer_engine` 且安装包支持时用 `TEGatedDeltaNetAttention`。`transformer_impl="transformer_engine"` **不等于** GDN 核心递推一定由 TE 执行 |
| 输出门、out_proj、残差 | `_gated_norm_and_a2a` 内的 `_apply_gated_norm` 按开关选 `fused_gated_norm(...)`，或 `self.out_norm(x.reshape(...))` 后乘 `self.act_fn(gate.float())` 再转回输入 dtype。这里是 **SiLU(z)**，非全注意力的 sigmoid。输出走 `self.out_proj`（TE 行并行 Linear），再走 mixer 的 BDA。训练 chunk 路径不是 decode 的单步 `causal_conv1d_update` |

**表 2：GDN 的列/行投影可以与全注意力共享 TE 封装，但中间执行的是卷积与分块状态更新，而非 QK score。**

## 5. 同一个图文 SFT batch 中，哪些“同名算子”并不相同？

- **视觉 patch**：[Bridge `Qwen3VLVisionPatchEmbed`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/utils.py#L29-L65) 先 `view`，再 `self.proj(...)`，这里是 `torch.nn.Conv3d`，kernel 和 stride 均为 `(2,16,16)`。它不是文本 GDN 的 causal Conv1d。
- **27 层视觉 Transformer**：[Bridge 模型构造](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c031e61d/src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/model.py#L375-L395) 先取 Core `get_vit_layer_with_transformer_engine_spec()`，再替换 attention 类为 `Qwen3VLSelfAttention`。ViT spec 用 `AttnMaskType.no_mask`，视觉网格通过分段长度区分；普通 QKV 无语言输出门。9B 是 16 头×72、hidden 1152。视觉 MLP 是 `1152→4304→1152`，Bridge 视觉 config 设置 `gated_linear_unit=False`、`partial(F.gelu,approximate="tanh")`，不是文本的 `bias_swiglu_impl`。视觉 pre-norm 是 LayerNorm，不是 RMSNorm。
- **视觉 merger**：`Qwen3VLVisionPatchMerger.forward` 是 `patch_norm → view(-1,4608) → linear_fc1 → nn.functional.gelu → linear_fc2`。构造绑定分别为 `TENorm`、`TEColumnParallelLinear`、`TERowParallelLinear`；此处 **单独 norm**，FC1 不是文本的 `TELayerNormColumnParallelLinear`。四个 1152 宽的空间位置合并后 `4608→4608→4096`。Bridge 将结果按 `combined_embeddings[vision_mask]=vision_embeds` 写回 embedding，然后送入上述 decoder。纯文本 microbatch 不应计入非空图像的卷积与 27 层视觉计算。

## 6. 读训练 trace 时如何验证，而不重复计数

以一次含图 microbatch 为单位：先看模块路径 `layers.6.self_attention.linear_qkv/core_attention/linear_proj` 和 `layers.7.mlp.linear_fc1/linear_fc2`；再看 Core 标出的 NVTX 区间 `core_attention`、`linear_proj`、`linear_fc1`、`linear_fc2`，以及 GDN 的 `in_proj`、`fused_streamed_pre_gated_delta_rule`、`gated_delta_rule`。前者是模块边界，后者是时间范围，两者可能包含同一批 kernel，不能相加。SwiGLU 是函数调用，不一定能靠 `named_modules()` 找到独立模块。是否选了 Flash/Fused/Unfused，以该次运行的 TE backend 日志或 profiler 为准。

对 backward 也要分清边界：TE Linear 的 autograd 路径分别计算 dgrad 和 wgrad（容器 `module/linear.py`、`module/layernorm_linear.py` 的 `general_gemm` 调用）；列并行的 dgrad 在适用时归约，不能简单复制前向行并行的通信位置。SwiGLU 的反向属于所选 `torch.autograd.Function`，并非第二次 forward SiLU。主干每次 **24 个 GDN、8 个全注意力、32 个 FFN**；本 SFT recipe 另启用 1 层 MTP，统计整步时另列，不混入这 64 个 position。

**本地对照索引**：Core 封装到 TE 类的继承与参数见 [`extensions/transformer_engine.py`](https://github.com/NVIDIA/Megatron-LM/blob/74f26597/megatron/core/extensions/transformer_engine.py) 的 `TENorm`、`TELinear`、`TELayerNormColumnParallelLinear`、`TERowParallelLinear`、`TEDotProductAttention`。第三方实现可从 dev container 内 `/opt/venv/lib/python3.12/site-packages/transformer_engine/pytorch/` 下的 `module/{linear,layernorm_linear}.py` 和 `attention/dot_product_attention/{dot_product_attention,backends}.py` 直接对照。本文未运行 SFT，不将条件分支当作实测 kernel 清单。
