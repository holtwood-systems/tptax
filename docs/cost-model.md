# 成本模型：HCCL 通信的两区制结构与 TP 逐步算账

## 1. 测量方法

`benchmarks/hccl_allreduce.py`：bf16 全 1 张量， warmup 10 次 + 计时 20-50 次，
`torch.npu.synchronize` 卡墙钟，消息从 4KB 扫到 1GB。
`benchmarks/hccl_sweep.py` 扩展到 4 种集合原语 × 2/4/8 rank × 256B-256MB。
原始数据：`data/hccl-allreduce-2x910b1.json`、`data/hccl-sweep-8x910b1.json`。

## 2. 两区制模型

allreduce 实测曲线（2×910B1，HCCS 互联）：

| 消息 | 延迟 | 有效带宽 |
|---|---|---|
| 8–262 KB | **~0.16 ms（平台）** | 0.1–1.6 GB/s |
| 4 MB | 0.26 ms | 16.1 GB/s |
| 16 MB | 0.98 ms | 17.2 GB/s |
| ≥256 MB | 线性 | **18.5 GB/s（渐近）** |

```
t(m) ≈ 160 μs + m / 18.5 GB/s
```

- **平台区**：小消息延迟恒定，是同步+启动开销，带宽利用率趋零
- **线性区**：大消息按链路带宽计价，18.5 GB/s 是 2 卡 HCCS 单链路渐近值

关键物理事实：18.5 GB/s 远低于 HBM 带宽（实测 ~1600 GB/s）——HCCL 流量走
die 间 HCCS 链路而非显存。decode 的权重读取是 ~1.5 TB/s 量级，**片上 matvec
比跨片流式传输快约 80 倍**，这是小消息 TP 通信无法被计算掩盖的物理原因。

## 3. 全矩阵修正（2/4/8 卡）

| world | allreduce 延迟底 | allreduce 256MB 总线带宽 | allgather 峰值 | reduce_scatter 峰值 |
|---|---|---|---|---|
| 2 | 146 μs | 37.0 GB/s | 36.3 GB/s | 35.3 GB/s |
| 4 | 147 μs | 122.0 GB/s | 67.8 GB/s | 66.5 GB/s |
| 8 | 189 μs | 480.1 GB/s | 116.1 GB/s | 121.7 GB/s |

三个要点：

1. **延迟底几乎不随卡数变**（146→189μs）：它不是 hop-count 线性项，
   而是同步原语的固定成本。指望「TP 卡数多了通信就摊薄」在 decode 消息量级不成立。
2. 总线带宽随卡数大涨（w8 相对 w2 ~13×），但**只对线性区消息有意义**。
3. broadcast 峰值约为 allgather 一半（单向扇出特征），p2p 单向 ~19.9 GB/s
   三个 world 完全一致——单链路物理天花板。

## 4. 代入 transformer decode 逐步算账

TP-N decode 每层做 2 次 allreduce（attn 输出 + MLP 输出），消息量 = `bs × hidden × 2B`（bf16）。
以 Qwen3-8B（hidden 4096，36 层）为例：

| bs | 单次消息 | 单次成本 | 每步通信税（×2×36） | 对照 TPOT | 占比 |
|---|---|---|---|---|---|
| 1 | 8 KB | ~0.16 ms | **~11.5 ms** | ~13 ms | **~88%——净负** |
| 32 | 256 KB | ~0.17 ms | ~12 ms | ~25 ms | ~45% |
| 128 | 1 MB | ~0.15–0.3 ms | ~11–22 ms | ~70 ms | 15–30% |

读法：

- bs 从 1 到 128，消息从 8KB 涨到 1MB——**全部落在延迟平台区**，每次 allreduce
  恒定 ~150-190μs，带宽一点忙都帮不上。
- 通信税的绝对值 ~11-12ms/步**基本不随 batch 变**，变的是它占 TPOT 的比例。
- 想让带宽开始有意义，单消息要 ≥16MB——即 `bs × hidden × 2B ≥ 16MB`，
  对 hidden 4096 意味着 bs ≥ 2048，远超常规 serving 的 decode batch。

## 5. 决策规则（推导终点）

```
TP 值得付税  ⟺  显存/容量收益 × 复用度  >  n_allreduce × 延迟底  (每 decode 步)
```

两个显然成立的分支：

- **模型单卡装得下 + 延迟敏感** → 副本。TP 税是纯支出没有收入。
- **模型单卡装不下** → 被迫 TP/PP。此时买的是显存，通信税是入场费，
  优化方向是压缩延迟底（定制 allreduce、overlap）而不是假装它不存在。

## 6. 与引擎现实的关系

生产引擎未必走 HCCL 原语直通：vLLM 等有 custom allreduce 小消息优化路径
（_CUDA 上是 one-shot/two-shot kernel_）。本仓测的是「原语成本下限」，
它回答的是结构问题（小消息必然 latency-bound），不否定引擎层优化空间——
如果你的引擎/平台有定制路径，用本仓脚本同形状对比，差值就是引擎优化的兑现度。
