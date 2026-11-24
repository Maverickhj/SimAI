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

## Python 和 C++ 代码导航

**VS Code**：将 `SimAI/` 作为工作区根目录打开，而不是打开上一级 `train_sim/`。在扩展视图确认 `detachhead.basedpyright` 和 `clice-io.clice` 已在当前远端启用：**SSH 主机**与**附加的容器**是两个不同的扩展安装位置。工作区设置停用 Microsoft Python 扩展的默认语言服务器以及 C/C++ 扩展的 IntelliSense；若另装了 Pyright 或 clangd，请对该工作区禁用它们，避免重复诊断。

**omp**：从仓库根目录启动新会话。omp 按启动目录查找项目配置，不会从父目录向下查找。

```bash
cd /ossfs/workspace/train_sim/SimAI  # 附加容器内则用 /opt/train_sim/SimAI
omp
```

omp 优先使用当前 PATH 中的 `basedpyright-langserver` 和 `clice`；否则复用当前主机 VS Code 扩展自带的服务器，basedpyright 还需要 `node`。两个客户端读取相同的编译命令，但 clice 索引使用不同的本地缓存目录，避免同时打开工程时争抢写锁。

两个客户端共用根目录的 `pyrightconfig.json` 和 `clice.toml`。basedpyright 分别以 `aicb/`、`vidur-alibabacloud/`、`ns-3-alibabacloud/simulation/` 为各自的导入根。要解析第三方 Python 包，所选解释器也须已安装这些依赖；在附加容器里可用 **Python: Select Interpreter** 选择 `/opt/venv/bin/python`。

容器重建、更换编译器、切换源码版本或增删 C++ 源文件后，在**运行语言服务器的一侧**进入 `SimAI/` 执行 `python3 scripts/configure-clice.py`，刷新 Analytical、SimCCL 和 ns-3 的本地编译数据库。宿主和容器的绝对路径不同，数据库不能互拷。

检查导航：在 `aicb/workload_applyer.py` 对导入的 `WorkloadWriter` 执行“转到定义”，应打开 `aicb/utils/utils.py`。在 C++ 文件中可用 **clice: Show Compile Command** 查看实际采用的编译参数。如果换了工作区或安装位置，请先确认打开的目录和扩展所在的远端，再排查 include 路径。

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
