# Qwen3.5-9B SimAI 标定踩坑记录

配套[标定方案](Qwen3.5-9B-SimAI标定方案.md)。按问题追加条目，保留触发条件、对照数据、对标定的影响及规避方法。

## 001 · NCCL 逐笔 TUNING 日志写 NAS，把通信延迟测成毫秒级（2026-11-26）

**触发条件。** 在四张 L20Y 上测 32 MiB BF16 SUM、in-place AllReduce，设置 `NCCL_DEBUG=INFO`、`NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING`，并把 `NCCL_DEBUG_FILE` 指向 NAS。`TUNING` 打印每笔 collective 选用的算法、协议和通道；去掉它只是不再打印，**不会关闭 NCCL 的算法选择**。当前流在 `dist.all_reduce()` 调用前后记录 CUDA event，若主机没有及时提交后续工作，事件之间也可能包含设备等待，不是裸传输时间。

**实测证据。** 保持四卡和计时方法不变，交错执行三种日志配置，各独立启动三次。每轮测 50 笔，每笔取四个 rank 的最大耗时。

| 唯一改变的日志条件 | 三轮单笔 P50（µs） | 三轮单笔 P95（µs） |
|---|---:|---:|
| INFO 含 TUNING → NAS | 380 / 6413 / 6559 | 7286 / 7361 / 10850 |
| 相同 INFO → 本地 tmpfs | 383 / 377 / 361 | 409 / 486 / 368 |
| INFO 去掉 TUNING → NAS | 371 / 364 / 371 | 422 / 551 / 402 |

**标定影响。** 第一种配置复现了旧基准的 **6.546 ms**；即使某轮 P50 看起来正常，P95 仍超过 7 ms。不逐笔打印时，同库原生 `nccl-tests` 单笔为 **349.46 µs**，PyTorch 为 **363.84 µs**。旧时间不能用于拟合链路带宽：改以原生单笔作参考，原 Analytical（934 µs）和 ns-3（547.30 µs）是**偏慢**，不是偏快。对照定位的是观测干扰，没有把每个慢样本精确分解成 NAS 写入时间。

**规避方法：分两轮启动。**

```bash
# 诊断轮：确认算法、协议和通道。进程退出后再把日志复制到 NAS。
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING
export NCCL_DEBUG_FILE='/dev/shm/nccl.%h.%p.log'

# 正式计时轮：启动新的进程组前执行；不要复用诊断轮样本。
export NCCL_DEBUG=WARN
unset NCCL_DEBUG_SUBSYS NCCL_DEBUG_FILE
```

训练代码、数据集和测量完成后的归档仍可放 NAS；应避开的是**计时窗口内的逐笔远端日志写入**。复测保留逐 rank 数据，同时看独立启动的 P50 和 P95，不挑最快的一轮。

证据（按项目 NAS 布局）：[复测报告](../../../runs/ar-diag-20261126T022917Z/results.md) · [逐轮原始统计](../../../runs/ar-diag-20261126T022917Z/logs/runs.csv) · [原生 NCCL 对照方法](../../../runs/ar-diag-20261126T022917Z/native/method.txt)。

## 002 · 不要把受日志干扰、算法不同的两个点合成一个带宽（2026-11-26）

旧校准把 8 MiB（实机 NVLS/SIMPLE）和 64 MiB（实机 Ring/SIMPLE）的 BF16 AllReduce 有效 busbw 取中位数，得到 Analytical `-nv 50.17 GiB/s`；ns-3 用同一批受干扰的实测时间选中了最低候选链路 `850 Gbit/s`。二者都经过拟合，但不能沿用。

**单变量证据。** 对同一份 TP4 workload 的 32 MiB AR，原生单笔基线为 349.462 µs。Analytical 只将 `-nv` 换成干净的 **64 MiB 单笔** busbw 139.8324 GiB/s，预测从 934 降为 335 µs。ns-3 仅将每卡到 NVSwitch 的链路从 850 改为 1275、1700 Gbit/s，预测分别从 547.299 降为 384.957、306.576 µs。反之，保持 850、把发送启动延迟置零，仍需 476.499 µs：六轮 Ring 的启动等待确有贡献，但消除等待也不足以补救带宽过低。

**规避方法。** Analytical 的输入是 collective 有效 busbw（GiB/s）；ns-3 的输入是拓扑链路速率（Gbit/s），还会单独模拟流依赖、启动和传输。两者不能直接换算后互填。按算法/协议分组，用干净的同口径样本拟合；预登记新尺寸验收。32 MiB 已用于诊断，不能再作为独立放行点。未改正式锁参。[单变量回放及元数据](../../../runs/ar-diag-20261126T022917Z/bw-sensitivity/) · [原生各尺寸实测](../../../runs/ar-diag-20261126T022917Z/native/results.txt)。
