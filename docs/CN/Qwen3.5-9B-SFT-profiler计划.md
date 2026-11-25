# Qwen3.5-9B 图文 SFT：算子 profiling 计划

目的：验证[层调用链](Qwen3.5-9B-SFT-Transformer层调用链.md)中的模块、实际后端和通信边界。先做可重复的单步归因，不测最大吞吐，不将 L20Y 结果标成 H100 结果。

## 运行前置条件

- 实查 dev container 可见 4 张 L20Y，每张 81559 MiB，检查时均只用 2 MiB。PyTorch 为 2.12.0a0 的 NVIDIA 构建，报告支持 CPU/CUDA profiler activity；已安装 Nsight Systems 2026.2.1。资源不是预留，开跑前重新确认。Core 实际从挂载的 `/opt/Megatron-Bridge/3rdparty/Megatron-LM` 导入。
- **当前不能直接跑 demo**：Bridge `c031e61d` 的 `run_recipe.py --help` 在模型注册阶段导入 `glm53flash_bridge.py`，当前 `/opt/venv` 的 `transformers` 不提供 `Glm5NextForConditionalGeneration`。错误发生在选择 Qwen recipe 之前，与显存无关。先按此提交的依赖锁在隔离环境对齐 Bridge、Core 和 Transformers，保留现有 GPU 软件栈；检查 TE、FLA、causal-conv1d 的实际可用性。不通过注释注册或关闭 GDN 来绕过。过关标准：CLI 可导入、9B recipe 可解析、4 rank NCCL 可通信、小 CUDA profiler trace 含真实 GPU kernel。
- 已检查的 `/data/hf`、`/data/checkpoints` 为空。先查其他已有快照；若无，将固定 revision 的 `Qwen/Qwen3.5-9B` 权重及 processor 缓存至 NAS，参照 `examples/models/qwen/qwen35_vl/conversion.sh` 的 **import** 生成 Megatron checkpoint。记录 revision、转换版本和加载日志；不使用随机初始化冒充预训练 SFT。

## 固定实验合同 P0

| 项 | 唯一基线值 |
|---|---|
| 模型/入口 | `qwen35_vl_9b_sft_config` + `qwen3_vl_step`，用容器内 `torchrun --standalone --nproc_per_node=4 scripts/training/run_recipe.py`，不用 Slurm |
| 并行 | 单机 4 rank；TP=4，PP=1，CP=1，DP=1，SP 关闭，无 VPP、无 EP |
| batch | MBS=1，GBS=1，固定 batch、不 ramp up。`num_microbatches=GBS/(MBS×DP)=1`；一个 optimizer step 恰好一个 forward/backward。不是另配一个梯度累积开关 |
| 序列 | `model.seq_length=dataset.seq_length=512`；训练侧物理 tokens/labels 必须都是 `[1,512]`。关闭 packing，固定 padding 和位置布局；记录 non-pad 数、监督 token 数，不把 512 当作有效 token 数 |
| 视觉 | 每条恰有一张固定图、固定 prompt/answer；目标 processor 输出 `grid_thw=(1,14,14)`，即 196 个 patch、49 个 merger 输出。固定 resize/像素预算；验 processor 输出而非仅记录原图尺寸 |
| 训练路径 | BF16 mixed，ViT、merger、语言主干全训练；保留 1 层 MTP、loss scaling 0.1。保留原 recipe 的 GDN fusion、attention backend auto、distributed optimizer；关重计算、CUDA graph；禁 eval、周期性保存和在线 logger |

优先从 CORD-v2 固化一条可监督样本，保存图像、标注、预处理设置和 SHA；本地重复该样本供所有 step 使用。不是数据集质量测试。检查实际 batch：若 collator 只 pad 至 batch 最长或某个 multiple，显式使用定长 padding；不能为凑长度截断视觉占位或答案。任一 shape、49 个占位或正数监督 token 不满足，就停在数据阶段，不进入采样。

## 执行顺序与通过条件

1. **无 profiler 冒烟**：相同 P0 跑两次 optimizer update。记录解析后的最终配置、4 rank 拓扑、真实 `num_microbatches`、输入 shape、loss、grad norm、每卡峰值显存。要求参数确实加载、loss/grad 有限、无 OOM。不要通过改 TP、冻结视觉或关闭 MTP 来让基线“通过”；如需减小 S，另命名实验并重建参照。
2. **PyTorch Profiler：建立算子对应关系。** 从相同初始 checkpoint 和 seed 重启，6 步；用 `ProfilingConfig` 设置 `use_pytorch_profiler=True`、`profile_ranks=[0]`、`profile_step_start=3`、`profile_step_end=4`、`pytorch_profiler_collect_shapes=True`、首轮关闭 callstack。Bridge 使用 wait/warmup/active schedule，此配置的 active 长度为 1；用导出 trace 的 `ProfilerStep` 标记确认捕获了完整 forward、backward 和 optimizer，不单靠日志步号推算。rank 0 记录、其余 rank 正常参与训练。输出位置为 `tensorboard_dir/../torch_profile/rank-0.json.gz`。若自定义模块在 trace 中不可区分，只给代表性层加临时 `record_function`/NVTX 范围，不导出 tensor 或每层强制同步。
3. **Nsight Systems：核对 GPU kernel 和 TP 通信。** P0 再独立跑一次，用 `use_nsys_profiler=True` 而非同时启用两个 profiler。先确认容器允许 CUPTI/CUDA tracing；使用 CUDA profiler API capture range 配合 Bridge 的 start/stop；采 CUDA、NVTX、NCCL 可见事件。打开 Core 的 NVTX ranges 并核实 timeline 有对应标签。先查 rank 0 的调用与 GPU correlation，需比较 collective 等待时再采全部 rank，按 rank 区分报告。TE backend 选择用该次运行的 TE 日志或 trace 佐证。若 CPU 栈不可用但 CUDA 可采，不据此断言算子没有执行。
4. **归因，不只贴截图。** 对 `layers[0]` 的 GDN 标出 `in_proj → pre-delta fusion → chunk delta rule → gated norm → out_proj`；对 `layers[6]` 标出 `linear_qkv → Q/K norm、RoPE → DPA → gate → linear_proj`；对 `layers[7]` 标出 `linear_fc1 → SwiGLU → linear_fc2`。另列 ViT/merger、MTP、loss 与 optimizer。逐项记录「预期接口、实测事件、rank/shape、次数、CUDA 时间、collective、证据或未解析原因」。DPA 若确认为融合后端，将 QK score/softmax/PV 标为同一 kernel 内部语义，不填虚构的三个时长。

## 数量与字节验算

一次主干前向应有 24 GDN、8 全注意力、32 FFN；另有视觉 27 块及 MTP，不混入主干计数。TP=4 时首个全注意力 QKV 本地宽度 2560，文本 FC1 本地宽度 6144，SwiGLU 输出 3072。SP 关闭时，普通行并行 FC2 的前向归约张量为 `512×1×4096×2 = 4 MiB`（BF16）；这是逻辑 payload，非链路流量。DP=1 不应解释成跨 DP rank 的梯度同步。不要用 CUDA kernel 条数代替层数，也不要把嵌套 range、异步 kernel 和 NCCL 时间直接相加。

## 产物及边界

固定样本和 processor manifest 放 `/opt/train_sim/inputs/qwen35-9b-sft-profile/`；每次运行在 `/opt/train_sim/runs/<run-id>/` 保留最终配置、源码和软件版本、命令、数据哈希、每 rank 日志、trace、对应表。大 trace 先写本地盘，完成后复制到 NAS。第一轮交付的是算子对应关系；单步带 profiler 的时间不能当作稳定性能基线。需要给 SimAI 校准时，另开相同配置的多稳态步重复采样，报告方差与 profiler 开销。
