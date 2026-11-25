# Qwen3.5-9B 图文 SFT：两轮 profiler 实测

**结论：**同一配置独立训练两轮，每轮训练 6 步，但只保留一个采集窗口。PyTorch 的 rank 0 trace 给出算子次数和 shape；Nsight Systems 把 CUDA kernel 关联到发起调用的 Core NVTX 区间。前者回答“跑了几次、多大的张量”，后者回答“这一层实际启动了什么”。算子与模型的静态对应见[层调用链](Qwen3.5-9B-SFT-Transformer层调用链.md)。

## 1. 实验条件

- 容器 `minimind-megatron-bridge`，4×L20Y；Bridge `c031e61d`、Megatron-Core `74f26597`、TE `2.16.0+b9d690e0`、Nsight Systems `2026.2.1`。
- 两轮都从 `/data/checkpoints/Qwen3.5-9B` 初始化，不接续上一轮的优化器状态。原始权重 revision 为 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。
- BF16、TP=4、DP=PP=CP=1、SP 关闭；MBS=GBS=1，因此每个 optimizer step 恰有一个 microbatch。保留视觉塔和一层 MTP。
- 同一份本地 CORD-v2 样本，实际文本输入 `[512,1,4096]`（S,B,H）。**视觉尺寸与计划不同**：trace 中 ViT 输入 `[784,1,1152]`，merger 合并后有 **196** 个视觉位置；不是原计划的 196 个 patch、49 个视觉位置。本文结果均按实测尺寸解释。

## 2. 实际运行方式

在外层 Pod 用 `/ossfs/workspace/container-runtime/minimind/container shell` 进入 dev container，以下命令均在容器内运行。`train.sh` 是本次实验的启动包装，不是官方 profiler 脚本；底层是 `python -m torch.distributed.run --standalone --nproc_per_node=4 scripts/training/run_recipe.py --recipe qwen35_vl_9b_sft_config --step_func qwen3_vl_step`。它指定上述 checkpoint、定长 padding 和本地样本，末尾透传 CLI 参数，因而两轮的 `train.train_iters=6` 覆盖其单步默认值。

下面保留实测命令及路径；复跑时请换新的 `r`、`d`，避免覆盖日志或因同名 Nsight 报告已存在而失败。

```bash
set -eu
r=/opt/train_sim/runs/q35-profile
d=/tmp/q35-profile
launcher=/opt/train_sim/runs/q35-step1/train.sh
mkdir -p "$r" "$d/tb"
common=(train.train_iters=6 profiling.profile_step_start=3 profiling.profile_step_end=4
        'profiling.profile_ranks=[0]' profiling.nvtx_ranges=true logger.tensorboard_dir="$d/tb")

# 第一轮：Bridge 自带的 torch.profiler.profile + Chrome trace 导出。
bash "$launcher" "${common[@]}" profiling.use_pytorch_profiler=true \
    profiling.pytorch_profiler_collect_shapes=true >"$r/torch.log" 2>&1
cp -a "$d/torch_profile" "$r/"

# 第二轮：全新训练进程。外部 nsys 抓 CUDA/NVTX，Bridge 触发 capture range。
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop --output="$d/qwen" \
    bash "$launcher" "${common[@]}" profiling.use_nsys_profiler=true >"$r/nsys.log" 2>&1
cp "$d/qwen.nsys-rep" "$r/"
nsys export --type sqlite --output="$d/qwen.sqlite" "$d/qwen.nsys-rep"
python "$r/analyze.py" torch >"$r/operators.tsv"
python "$r/analyze.py" "$d/qwen.sqlite" >"$r/ranges.tsv"
```

## 3. 窗口：训练步、profiler step、rank 是三个不同口径

**PyTorch。** `src/megatron/bridge/training/profiling.py` 把 `start=3,end=4` 译为 `schedule(wait=2,warmup=1,active=1,repeat=1)`；这是 **profiler 的时钟，不是四个额外的训练步**。文件里实际只有 `ProfilerStep#3` 一个标记。尤其不要直接把 `#3` 换成日志里的 `iteration 4/6`：Bridge 在进入循环前 `prof.start()`，在每轮训练开始前调用 `prof.step()`。按这版实现，profiler 时钟在第一轮训练前就从 0 推进到 1，`#3` 对应第三次训练更新。两轮适合对照同形状的算子，不是同一次参数更新的两份同步 trace。

**Nsight。** 不使用上述 PyTorch schedule。Bridge 在循环入口检查零基 `train_state.step==3` 时调用 `cudaProfilerStart()`；处理完这次更新、步数递增到 4 后调用 `cudaProfilerStop()`。因此是第 4 次训练更新。开始前的更新在真实训练而非空转；采集后继续训练到 6 步，是为了确认导出和正常退出，不是必须训练 6 步才能 profile。

**Rank。** `profile_ranks=[0]` 意味着 rank 0 生成 PyTorch 文件、触发 Nsight API；`nsys` 包住整个四进程 launcher，报告可能包含其他进程。下方所有单步次数取自 rank 0 的 PyTorch trace。`ranges.tsv` 用 CUDA correlation ID、进程和发起线程上的 NVTX 区间关联 kernel，只用于归属，不将其累计次数解释为单卡层数。

## 4. 对照结果

表 1 从投影、计算核到归约逐项列出证据。权重形状为 TP 本地 `[out,in]`；以下“次”均指单个采集窗口，不含另外五步。

| 结构 | PyTorch / CUDA 实测 | 对原算子分析的判定 |
|---|---|---|
| GDN 输入与状态更新 | `_LayerNormLinear` 权重 `[3088,4096]` 24 次；Nsight 的 `fused_streamed_pre_gated_delta_rule` 内有 `_conv_silu_project_kernel` 和 `_compute_g_and_beta_kernel`，`gated_delta_rule` 内有 `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 24 个 GDN mixer 走融合预处理和 chunk delta rule，不是 softmax。该名字含 `fwd` 的 kernel 在完整训练 trace 中出现 48 次，不能据此认定有 48 层 |
| 全注意力 QKV、score、PV | `[2560,4096]` 的 `_LayerNormLinear` 9 次；`core_attention` 区间命中 `cudnn_generated_fort_native_sdpa_sm90_flash_fprop…128x256…`，rank 0 看见对应 fprop/bprop 各 9 次 | 与 8 个文本全注意力 + 1 个 MTP 一致；命中的是 **cuDNN 融合 SDPA**，不是独立 `baddbmm → softmax → bmm`。不能拆报 QK score、softmax、PV 的独立耗时 |
| 文本 FC1、SwiGLU | FC1 `[6144,4096]` 33 次；`TritonSwiGLUFunction` 输入 `[512,6144]` 33 次，`TritonSwiGLUFunctionBackward` 33 次 | 32 个主干 FFN + 1 个 MTP FFN；本轮确实走 Triton，不是仅根据源码猜测 |
| 文本 FC2、TP 归约 | `_Linear` 输入 `[512,1,3072]`、权重 `[4096,3072]` 33 次；Nsight `mlp.forward.linear_fc2` 区间关联 `ncclDevKernel_AllReduce_Sum_bf16_RING_LL`；PyTorch 亦见 BF16 `[512,1,4096]` 的 AllReduce | FC2 行并行输出有 TP 归约。单次文本残差张量是 **4 MiB**，不是网络线上发送量。整步 `nccl:all_reduce` 还含其他投影和反向，不能全部归到 FC2 |
| ViT、merger | 视觉 QKV `[864,1152]` 与 FC1 `[1076,1152]` 各 27 次；cuDNN 视觉尺寸 SDPA fprop/bprop 各 27 次；merger 的 Linear 输入 `[196,4608]` | 27 个视觉块都参与训练；视觉 FFN 不应混入语言侧的 33 次 SwiGLU |

**表 1：rank 0 的 shape/次数验证层结构，Nsight 核对实际后端与 NCCL 发起位置。**

## 5. 在哪里复核

NAS 根目录：`/ossfs/workspace/train_sim/runs/q35-profile/`；容器内对应 `/opt/train_sim/runs/q35-profile/`。`torch_profile/rank-0.json.gz` 可用 Perfetto 查看时间线和 `Input Dims`；`qwen.nsys-rep` 可用 Nsight Systems 打开；`torch.log`、`nsys.log` 保留每步训练日志。`operators.tsv` 是按名称筛选的事件摘要，并非全部算子；`ranges.tsv` 是 NVTX→kernel 匹配摘要。需要改变视觉 token 数或标定 SimAI 耗时时，应固定并记录 processor 实际网格，另采不带 profiler 的多步稳态时间，不把这一次采集的壁钟时间当作基准。
