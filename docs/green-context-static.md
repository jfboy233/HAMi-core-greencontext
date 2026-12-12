# Green Context 静态 SM 切分原型

## 1. 目标与实现边界

仅替换 HAMi-core 在被支持的 CUDA kernel 提交路径上的时间维度限流，不改动显存分配器，不引入节点级 daemon、动态租约、运行时重分区或弹性机制。

现有 HAMi 的 `CUDA_DEVICE_SM_LIMIT` 是通过 kernel 提交前的 `rate_limiter` 控制计算利用率，不能指定具体 SM。libsmctrl 分支则在 launch 的底层描述符中设置 TPC mask。新后端走 NVIDIA 公共 Driver API，不解析 QMD，不依赖内部回调 ABI。

```text
Primary CUDA context                      Device SM resources
  ├── module / function                  cuDeviceGetDevResource
  ├── allocations                               │
  │    └─ HAMi quota check              cuDevSmResourceSplitByCount
  │                                             │
  └─ green streams ← green context ← cuDevResourceGenerateDesc
           │
        kernels
```

- 每进程只支持一个可见 GPU、一个 primary context、一个静态 Green Context。
- 使用原有 `CUDA_DEVICE_SM_LIMIT`（正数 `CUDA_DEVICE_SM_LIMIT_0` 可覆盖），不再要求人工填写组编号。实验性 backend 由 `HAMI_SM_BACKEND=green` 启用。比例先乘设备实际 SM 数向下取整，再按照 Driver 返回的最小合法资源块粒度向下对齐。小于最小块则拒绝；100%（包括 Green 模式下未设或设 0）请求全设备。
- `HAMI_GREEN_LEDGER_DIR` 指向同节点所有参与容器共享的可写宿主机挂载目录，与容器各自的显存记账 cache 不同。不需要 SM Server 或中心化调度程序。
- 绑定非阻塞的显式 stream：`cuStreamCreate` 和 `cuStreamCreateWithPriority`。在 `cuLaunchKernel`、`cuLaunchKernelEx`、`cuLaunchCooperativeKernel` 及相应 PTDS wrapper 检查 stream 归属。此模式不执行 HAMi 的 token bucket、计算暂停状态等待或 token 补充 watcher，但保留原有内存记账和其他基础功能。
- 不是任意 CUDA 程序的透明代替品。拒绝 default stream、blocking stream、CUDA Graph capture/launch/upload（Graph 节点的 context 才决定 SM 资源）、primary context reset。Green Context 由进程持有至退出；不支持创建后 fork 不 exec。动态并行和现有 hook 未覆盖的 API 不在实验范围内。上述限制避免通过普通 stream 无意中执行未限制的 kernel。
- 需 CUDA 12.5 及以上 Green Context stream API，项目本身的 CUDA SDK 构建要求仍适用。不要开启 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`。Hopper 上加载 CDP 模块还可能额外使用共享 SM，因此实验不使用 CDP。

## 2. 节点内去中心化 SM 互斥登记

Green Context 资源描述符和句柄属于本地进程。CUDA 官方文档描述的是同一次 split 生成的组，不提供跨进程稳定的组编号或节点级排他预留接口。因此不能将组索引当成全局 SM ID。

新原型以 GPU UUID 作为账本键，每个账本是宿主机上的一个稳定文件 inode。文件第 0 字节用于序列化一次分区申请，第 `SMID + 1` 字节的 POSIX 独占记录锁表示当前观察到的 SM 所有权。所有容器独立执行以下流程：

1. 查询设备 SM 资源，按最小合法粒度生成本进程候选资源组。
2. 获取分配事务锁，按百分比选取足够的连续资源组，创建临时 Green Context。
3. 运行内部短 kernel 采样 `%smid`；不等于期望 SM 数量就拒绝。
4. 尝试原子登记所有观察到的 SM ID。如果某个 SM 已锁定，回滚本次锁定、销毁候选 Context，尝试下一个候选。
5. 确认成功后保留该 Green Context 及 SM 记录锁，释放事务锁；应用 workload 才能开始提交。进程退出后 Linux 自动释放其记录锁。

这里的“去中心化”指没有长期运行的分配服务，不代表各容器可以完全不共享状态：所有参与者需要访问同一个宿主机 inode，Linux VFS 是互斥的原子仲裁者。不要在有活跃租户时删除或替换账本文件，也不要由同一进程另开后关闭相同 inode 的文件描述符。

部署时，一次性在宿主机建立共享目录（例如 `/var/lib/hami/green-sm`，按参与容器的 UID/GID 授予读写权限），所有实验容器采用同一 hostPath/bind mount：

```text
host: /var/lib/hami/green-sm
  -> container A: /run/hami-green   CUDA_DEVICE_SM_LIMIT=30
  -> container B: /run/hami-green   CUDA_DEVICE_SM_LIMIT=50
both: HAMI_GREEN_LEDGER_DIR=/run/hami-green, HAMI_SM_BACKEND=green
```

此目录不能只是两个同名但不同的容器本地目录。两者的显存 cache 继续各自独立。

这仍是**协作式实验原型**，并非硬件保证。首次采样可能在另一租户已经使用的 SM 上短时运行；采样无法证明资源集合在所有 kernel 类型下恒定；进程异常退出后文件锁释放与 GPU 残留工作的清理也不保证严格同步；其他未使用此后端的应用不受登记约束。当前一个 CUDA workload 进程等同于一个租户，多进程容器须另加容器身份和生命周期级共享租约。连续候选搜索可能因碎片拒绝请求，即使离散空闲 SM 总数足够。不会动态重分已有租户的资源。

即使实际 SM 集合不交叉，不同 CUDA context 仍可能受 GPU 调度、工作队列等约束而串行。尤其在不使用 MPS 时，需要验证独立进程的 kernel 是否真的重叠运行。

如果相同 GPU/Driver 上持续观察到 SM 集合交叉，或者 kernel 始终被时间片调度，则不能仅靠这个 Green Context 后端满足跨进程并发空间划分的目标。CUDA 13.1+ 的 MPS 静态 SM partition 可以作为独立对照；它不是本原型的实现方式。

### Linux / CUDA 测试

```bash
./build.sh
ctest --test-dir build -R '^green_partition$' --output-on-failure

# 示例：132-SM GH200/H100 SXM，64 + 64；剩余 4 SM 不使用。
mkdir -p /tmp/vgpulock
python3 test/benchmark/check_green_partition.py \
  --lib build/libvgpu.so \
  --probe build/test/green_partition_probe \
  --gpu 0 --percent-a 50 --percent-b 50 --expect-a 64 --expect-b 64 --rounds 5
```

GPU probe 使用共同账本、独立内存记账 cache，通过 `%smid` 获取实际执行过的 SM ID，验证两个进程各观察到 64 个不同 SM 且交集为空。也可测试 30% + 50%，在默认 8-SM 粒度的 132-SM GPU 上期望 32 + 64。首个 SM ID 不必是 0，SM ID 也不必连续。这个采样实验只能为特定硬件和 Driver 提供经验依据；应对每个目标环境、不同启动及运行顺序重复验证。

另外使用 Nsight Systems 的 CUDA kernel 时间线检查分别属于两个 PID 的 kernel 执行区间是否重叠。不能仅凭两个 CPU 进程的生命周期或 host 提交时间重叠来判断 GPU 空间并行。

建议进一步做三组对照：

1. 原生 CUDA 两进程共享 GPU，不限制 SM。
2. 原有 HAMi 时间限流，两进程各 50%。
3. Green Context 静态 SM 组（按实际 SM 数选择对齐的额度）。

每组分别跑 compute-bound 和 memory-bound、长短 kernel，观测 GPU kernel 重叠率、吞吐、P50/P99、SM ID 集合、DRAM 吞吐和 L2 命中；将 MPS 状态固定并记录 Driver / CUDA / GPU 型号。

## 3. HBM 显存额度、碎片与局部性

现有 HAMi 的 `src/allocator/allocator.c` 中的 `oom_check_impl` / `reserve_device_memory_impl` 是在容器的共享记账区中校验请求量与显存上限。实际普通内存分配经 `src/cuda/memory.c` 中的 `cuMemoryAllocate` 调用原生 `cuMemAlloc_v2`。VMM 和异步 pool 路径也是记账后调用原生 CUDA API，并未划出固定物理 HBM 地址区间。

因此，所谓显存“硬切分”是额度上限，不是 MIG 那样的物理 memory slice，也不是把一个 HBM stack 或 channel 专门分给一个容器。

| 层次 | 现象 | HAMi 额度的影响 |
| --- | --- | --- |
| 容量配额 | 容器 A 20 GiB 额度，用了 5 GiB；B 已到 20 GiB 上限，仍有请求 | A 的 15 GiB 空闲额度不一定被物理占用，但 B 不能越过其上限，即出现额度闲置 |
| 应用 allocator | PyTorch reserved、allocated 不同，大小不合适的空闲块；每个进程独立缓存 | 容器内不能直接复用其他进程的缓存块；异步内存池的已空闲但未归还物理内存也可能挤压其他容器 |
| 物理页 | 小块、页粒度及大页对齐导致内部碎片，物理页紧张 | 多进程并存会影响分配释放模式，但软件额度本身不强制产生不同容器的物理地址洞 |
| SM/HBM locality | 不同 SM 对不同 local memory domain 的路径距离可能不同 | SM 分组不自动决定显存放置。驱动默认分配仍可能落在其他 memory domain |
| L2/HBM 带宽 | 多租户争用共享缓存、互联、内存控制器、DRAM 带宽 | 显存容量配额及 Green Context SM 配额都不保证带宽或 L2 隔离 |

需要区分连续 GPU 虚拟地址与连续 HBM 物理页。CUDA VMM 允许把离散的物理内存映射进一个连续虚拟地址区间，所以普通分配返回连续虚拟地址并不代表一定要找到同样大小的连续物理 HBM 空间。

对支持多个 locality domain 的 GPU，较新 CUDA 公开了可显式选择 locality domain 的 Green Context SM 资源、VMM 物理分配和异步 pool。支持情况由设备和 Driver 决定；普通 `cudaMalloc` 不能用这套显式 locality API 直接指定域。后续可以研究将 SM 组与 domain-aware memory pool/VMM 绑定，但初始版本不需要主动搬迁显存或改 allocator。

### 从 GPU 结构理解 locality domain

```text
                 单一逻辑 GPU（双 die 示例，非具体芯片精确拓扑）
┌───────────────────────┐     die-to-die     ┌───────────────────────┐
│ GPC -> TPC -> SM      │ <----------------> │ GPC -> TPC -> SM      │
│     registers/L1/SMEM │       fabric      │     registers/L1/SMEM │
│          ↓            │                   │            ↓          │
│     L2 / memory fabric│                   │L2 / memory fabric     │
│          ↓            │                   │            ↓          │
│   memory controller   │                   │   memory controller   │
│          ↓            │                   │            ↓          │
│      local HBM        │                   │        local HBM      │
│  locality domain 0    │                   │   locality domain 1   │
└───────────────────────┘                   └───────────────────────┘
```

GPU 内的 SM 由 GPC/TPC 分组组织；每个 SM 具有寄存器、L1/共享内存等近端资源，访问 global memory 需要经过内存网络与控制器。若一个 GPU 由多个 die 组成，SM 访问邻近 die 的 HBM 可能比跨 die 更高效。Locality domain 是 CUDA 暴露的、便于计算和显存协同放置的一组资源，不等于 GPC、TPC、某一个 HBM stack 或 MIG 实例，具体数量应查询 `cudaDevAttrLocalityDomainCount`，不能仅从架构图推断。

示例：若将 A 的 kernel 固定在 domain 0 的 SM、但其主要 Tensor 在 domain 1 的 HBM，访问会穿过内部互联；若 compute 与 allocation 均放在 domain 0，则可以减少这部分跨域流量。L2 命中时不必每次走 HBM。域内与域间访问性能差异需要在实际硬件上测量。

第一阶段继续共享设备级内存分配；下一阶段才考虑用 `cuDevSmResourceSplit` 配置 locality domain，结合 `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN` 的 VMM 或异步 pool，并测试本地和远端放置。普通显存额度本身不会决定 locality。

### 推荐显存实验

- 固定 SM 切分，改变租户显存占用与分配/释放粒度，分别记录 framework active/allocated、reserved、真实设备 used/free 与 HAMi quota。
- 比较每个租户稳定、突发、不规则分配以及有无 pool trim 时，大块分配成功率、分配延迟和已分配总量。区分软件额度 OOM、缓存滞留和真正的设备内存不足。
- 用独立 compute-bound、单租户/多租户带宽 kernel 测试，观察 DRAM 带宽、L2 命中和长尾延迟。只有在硬件支持 locality domain 时再增加域内/跨域放置对照。

## 官方参考

- [CUDA 12.5 Green Contexts Driver API](https://docs.nvidia.com/cuda/archive/12.5.0/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)
- [CUDA Green Contexts programming guide（含 Graph 与 MPS 对照）](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html)
- [CUDA Virtual Memory Management](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html)
- [CUDA Stream-Ordered Memory Allocator](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html)
- [CUDA Locality Domains](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/locality-domains.html)
