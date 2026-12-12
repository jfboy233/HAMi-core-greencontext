# HAMi-core Green Context：静态 SM 空间切分

本项目基于 HAMi-core，使用 NVIDIA CUDA Green Context 的公开接口实现静态 SM 空间切分，同时保留 HAMi 原有的显存容量限制与 CUDA API 拦截机制。

当前版本为研究原型：仅实现比例化静态 SM 分配与节点内协作式互斥登记，不实现动态弹性、运行时 SM 重分区或中心化调度服务。

## 1. 实现目标

| 机制 | 原始 HAMi-core | Green Context 模式 |
| --- | --- | --- |
| 算力请求 | `CUDA_DEVICE_SM_LIMIT` | `CUDA_DEVICE_SM_LIMIT` |
| 算力控制 | Token Bucket / kernel 提交限流 | 静态 SM 集合 |
| 多租户协调 | 原有利用率监控 | 节点内共享 SM 账本 |
| 显存限制 | HAMi 容量配额 | 保持不变 |
| 动态弹性 | 不适用 | 暂不支持 |

Green Context 模式不使用 HAMi 原有的 Token Bucket、计算暂停状态等待或 token 补充 watcher。不修改应用 Kernel，也不修改 NVIDIA 私有 QMD 结构。

## 2. 实现架构

```mermaid
flowchart TD
    A["Container A / libvgpu.so"] --> GA["Green Context A"]
    B["Container B / libvgpu.so"] --> GB["Green Context B"]
    A <-->|SM 申请与登记| L["节点共享 SM Ledger<br/>GPU UUID + SM ID"]
    B <-->|SM 申请与登记| L
    GA --> SA["SM 集合 A"]
    GB --> SB["SM 集合 B"]
    SA --> H["共享 GPU / L2 / HBM"]
    SB --> H
    A --> MA["HAMi 显存配额 A"]
    B --> MB["HAMi 显存配额 B"]
    MA --> H
    MB --> H
```

每个容器中的 `libvgpu.so` 独立运行。Green Context 模式下，在受支持的非阻塞显式 Stream 创建路径上初始化资源分区，并在后续 Kernel 提交前检查 Stream 是否属于所选 Green Context。

### 2.1 比例化 SM 切分

仍然使用 HAMi 的 `CUDA_DEVICE_SM_LIMIT`（百分比）；单 GPU 场景下，正数 `CUDA_DEVICE_SM_LIMIT_0` 优先。

设 GPU 有 `N` 个 SM、申请比例为 `p%`、Driver 返回的最小合法 SM 资源组粒度为 `g`：

```text
target = floor(N * p / 100)
allocated = floor(target / g) * g
```

向下对齐确保实际分配不会超出请求比例。低于最小切分粒度的申请被拒绝。100% 单独处理，可以申请整个设备；Green Context 模式下，0 或未配置按 100% 处理。

以 132-SM GPU、8-SM 粒度为示例：

| 算力配额 | 请求 SM 数（向下取整） | 对齐后的 SM 数 |
| ---: | ---: | ---: |
| 25% | 33 | 32 |
| 30% | 39 | 32 |
| 50% | 66 | 64 |
| 75% | 99 | 96 |
| 100% | 132 | 132 |

实际设备的 SM 总数与切分粒度均由 CUDA Driver 查询，不能假设 SM ID 连续或切分粒度恒定。

### 2.2 节点内去中心化 SM 账本

CUDA 返回的资源对象和 Green Context 句柄属于创建它们的进程，不能将不同进程的本地分组编号直接当作全局物理 SM ID。

为此，本原型采用共享宿主机文件的 POSIX 字节范围锁进行协作式登记：

- 每张 GPU 的账本按 GPU UUID 命名。
- 文件第 0 字节用于串行化一次分配事务。
- 第 `SMID + 1` 字节用于登记观测到的 SM 互斥所有权。
- 候选分区的所有 SM 均登记成功才提交；冲突时回滚并尝试其他候选。
- 成功分配的记录锁在 workload 进程存活期间保留；进程退出时由操作系统释放。

分配流程：

1. 根据环境变量计算并对齐目标 SM 数量。
2. 用 `cuDeviceGetDevResource`、`cuDevSmResourceSplitByCount` 获得候选 SM 资源组。
3. 创建候选 Green Context，并运行短探测 Kernel 采集 `%smid`。
4. 检查不同 SM ID 数量是否等于预期，尝试登记互斥锁。
5. 成功后保留该 Context，为应用创建非阻塞 Stream；冲突则销毁候选、尝试下一组。

这不是区块链，而是针对同一节点 GPU 的共享状态协调机制。不需要独立的 SM Server 或 daemon，但要求所有参与容器访问同一个宿主机账本 inode。

## 3. 构建与部署

### 环境要求

- Linux，glibc，x86_64 或 aarch64。
- 支持 Green Context Stream API 的 NVIDIA Driver（CUDA 12.5+ 对应接口）。
- 满足本仓库现有构建要求的 CUDA Toolkit、CMake 和 C 编译器。
- 实验时使用单个可见 GPU、Primary Context、显式非阻塞 Stream。

```bash
./build.sh
```

生成的拦截库位于 `build/libvgpu.so`。

### 环境变量

| 变量 | 含义 |
| --- | --- |
| `HAMI_SM_BACKEND=green` | 启用 Green Context 实验后端；未设置时保留原行为 |
| `CUDA_DEVICE_SM_LIMIT` | 原有 HAMi 算力配额，如 `50` 或 `50%` |
| `CUDA_DEVICE_SM_LIMIT_0` | 设备 0 的正数配额覆盖 |
| `HAMI_GREEN_LEDGER_DIR` | 所有参与容器共享的可写宿主机挂载目录 |
| `CUDA_DEVICE_MEMORY_LIMIT` | 原有 HAMi 显存额度，如 `20g` |
| `CUDA_DEVICE_MEMORY_SHARED_CACHE` | 原有按容器独立的显存记账 cache |
| `LD_PRELOAD` | 指向编译生成的 `libvgpu.so` |

例如，容器 A 和 B 分别申请 30% 和 50% 算力。部署时先在宿主机建立共享目录，例如 `/var/lib/hami/green-sm`，并确保参与容器的 UID/GID 具有读写权限。将该目录 bind mount 到两个容器的 `/run/hami-green`，在容器内配置：

```bash
export HAMI_SM_BACKEND=green
export HAMI_GREEN_LEDGER_DIR=/run/hami-green
export CUDA_DEVICE_SM_LIMIT=30  # Container B 使用 50
export CUDA_DEVICE_MEMORY_LIMIT=20g
export LD_PRELOAD=/path/to/libvgpu.so
```

两个容器应拥有各自独立的 HAMi 显存记账 cache，但必须共用实际的宿主机 SM 账本目录。不要在有活跃租户时删除、替换或重建账本文件，否则会破坏锁的互斥语义。

## 4. 实验与验证

### 静态注册及模拟测试

```bash
python3 hack/check_cuda_hook_consistency.py
ctest --test-dir build -R '^green_partition$' --output-on-failure
```

单元测试使用模拟 CUDA Driver API，覆盖配额解析、粒度对齐、互斥冲突、回滚、资源不足、进程退出释放以及不受支持的调用。

### 真实 GPU 多进程测试

例如，对具有 132 个 SM、8-SM 默认分组粒度的 GPU，测试 50% + 30% 的异构分配：

```bash
mkdir -p /tmp/vgpulock
python3 test/benchmark/check_green_partition.py \
  --lib build/libvgpu.so \
  --probe build/test/green_partition_probe \
  --gpu 0 \
  --percent-a 50 --percent-b 30 \
  --expect-a 64 --expect-b 32 \
  --rounds 5
```

其中 `--expect-a` 和 `--expect-b` 仅用于验证，不是实际租户配置。

脚本启动两个独立进程，共用同一个节点账本，通过 `%smid` 判断实际 SM 数量和集合交集。不同 SM 集合互斥并不代表 Kernel 必然同时执行，因此还需使用 Nsight Systems 检查两个进程的 GPU Kernel 执行时间线。

提交时已通过 CUDA Hook 注册一致性检查及 Python SM 集合验证逻辑检查；本地 Windows 环境未安装项目所需的 Linux CUDA 构建环境，C/CUDA 编译、模拟 Driver C 测试及真实 GPU 测试尚待 Linux GPU 服务器验证。

## 5. 当前局限

- 当前一个 CUDA workload 进程对应一个租户，不支持单容器内多个 CUDA 进程共享同一租约。
- 仅支持一个可见 GPU、Primary Context 和显式非阻塞 Stream；默认 Stream、阻塞 Stream、CUDA Graph、Primary Context reset、创建分区后的 fork 不 exec 暂未适配。
- 不支持动态并行、未被现有 Hook 覆盖的提交路径及 MPS active-thread-percentage 模式。
- 观测 SM ID 的探测并非硬件级排他预留。探测可能临时运行于其他租户已登记的 SM；进程退出后的 GPU 清理与文件锁释放不保证严格同步；未使用该后端的进程也不受账本约束。
- 候选使用同一次 split 的连续资源组，不动态迁移已有租户，可能因资源碎片拒绝请求。
- Green Context 仅约束计算资源，不保证跨进程 Kernel 并发执行、L2/HBM 带宽隔离或显存局部性。

因此，本项目当前不能作为已验证的强隔离或安全边界使用。

## 6. 后续研究：GPU Locality Domain

HAMi 的显存硬限制是软件容量配额，并不提前划分某段物理 HBM。SM 空间切分也不自动决定显存位于哪个内存局部性域。

对支持多个 Locality Domain 的 GPU，可进一步研究计算和显存拓扑协同：将 Green Context 的 SM 资源与同一域上的 VMM 或异步 Memory Pool 配置关联，比较本地与跨域访问的延迟、带宽及多租户干扰。当前版本不修改显存分配器。

## 7. 代码结构

| 路径 | 功能 |
| --- | --- |
| [src/cuda/green_partition.c](src/cuda/green_partition.c) | 比例计算、Green Context 分区、候选探测与登记 |
| [src/cuda/green_lease.h](src/cuda/green_lease.h) | GPU UUID 账本与进程级 SM 记录锁 |
| [src/cuda/stream.c](src/cuda/stream.c) | Stream 创建拦截 |
| [src/cuda/memory.c](src/cuda/memory.c) | Kernel 提交检查及原有显存管理 |
| [test/test_green_partition.c](test/test_green_partition.c) | 模拟 Driver 单元测试 |
| [test/green_partition_probe.c](test/green_partition_probe.c) | GPU SM ID 探测 |
| [test/benchmark/check_green_partition.py](test/benchmark/check_green_partition.py) | 多进程互斥验证 |

更完整的设计说明见 [Green Context 静态 SM 切分与局部性分析](docs/green-context-static.md)。

## 参考资料

- [CUDA Green Contexts Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GREEN__CONTEXTS.html)
- [CUDA Programming Guide: Green Contexts](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html)
- [CUDA Programming Guide: Locality Domains](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/locality-domains.html)
- [Linux POSIX record locking](https://www.man7.org/linux/man-pages/man2/fcntl_locking.2.html)
