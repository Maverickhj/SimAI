# SimAI 开发容器

与 nano-vllm 一样，SimAI 复用外层 Pod 的 `minimind-megatron-bridge` 实例。启动、设备映射和 NAS 挂载由 `/ossfs/workspace/container-runtime/minimind/container` 管理。不要用 **Reopen in Container** 另建实例；退出开发时关闭终端或 VS Code 窗口即可，不要停止共享容器。

## 从外层 Pod 进入

```bash
cd /ossfs/workspace/container-runtime/minimind
./container status
./podman exec -it --workdir /opt/train_sim/SimAI minimind-megatron-bridge bash
```

## VS Code 附加（可选）

1. 用 Remote-SSH 连到外层 Pod，在该 SSH 主机的 VS Code 设置中将 `dev.containers.dockerPath` 设为 `/ossfs/workspace/container-runtime/minimind/podman`。必须使用这个包装脚本才能访问当前实例的 Podman 存储。
2. 执行 **Dev Containers: Attach to Running Container...**，选择 `minimind-megatron-bridge`，然后打开文件夹 `/opt/train_sim/SimAI`。
3. 若想复用仓库提供的编辑器设置，执行 **Dev Containers: Open Named Configuration File**，将本目录 `attached-container.json` 中需要的字段合并进去，再重新附加。它是附加配置模板，不是自动读取的 `devcontainer.json`；`workspaceFolder` 会影响此客户端以后附加到同名共享实例时的默认目录。

## 源码、构建与数据

容器内 `/opt/train_sim` 对应外层 NAS `/ossfs/workspace/train_sim`。在 `SimAI/` 编辑源码（含固定版本子模块）；`inputs/` 存 workload 和拓扑，`profiles/` 存实测数据，`runs/<实验编号>/` 存命令、版本、日志和结果。构建目录用本地 `/tmp`，不要从 NAS 源码树直接运行 `scripts/build.sh`：上游脚本会改写源码树下的构建目录，ns-3 构建还会替换后端目录。

例如，在容器内用本地副本构建并运行 Analytical：

```bash
set -e
src=/opt/train_sim/SimAI
build=$(mktemp -d /tmp/simai-analytical.XXXXXX)
run=$(mktemp -d /opt/train_sim/runs/analytical.XXXXXX)
cd "$build"
cp -a "$src"/{scripts,astra-sim-alibabacloud,SimCCL,example} .
MAKEFLAGS=-j12 ./scripts/build.sh -c analytical >"$run/build.log" 2>&1
test -x bin/SimAI_analytical
./bin/SimAI_analytical -w example/workload_analytical.txt -g 9216 -nv 360 -nic 48.5 -n_p_s 8 -g_p_s 8 -r smoke- >"$run/smoke.log" 2>&1
test -s results/smoke-EndToEnd.csv && cp results/smoke-EndToEnd.csv "$run/"
```

本环境已验证 GCC/G++ 13.3、CMake 3.31.6 下的 Analytical、SimCCL standalone v2.30 和 ns-3 + ASTRA MTP。可复用二进制、版本清单、仿真结果以及 SimCCL/ns-3 的复现脚本在 `/opt/train_sim/runs/compat-20261124-104628/`。这些用例是 CPU 仿真，不要求占用真实 GPU。
