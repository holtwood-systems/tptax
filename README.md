# tptax

**张量并行（TP）的通信税到底多大、什么时候值得付**——用可重跑的微基准量出来的答案。

本仓测量昇腾 NPU 上 HCCL 集合通信的「延迟底 + 带宽」两区制成本模型，
代入 transformer decode 的通信模式逐步算账，回答 serving 部署的核心问题：
**中小模型该用多副本还是张量并行？** 结论先行：

> **中小模型 decode 用副本不用 TP。** TP 的 allreduce 消息在真实 batch 下全部落在
> 延迟平台区（~150-190μs/次），带宽再大也用不上；N 副本吞吐近似线性扩展且零通信开销。
> TP 只在「显存装不下」或「batch 大到消息量离开延迟平台区（≥16MB）」时才值得。

## 核心数据（2/4/8×910B 实测，CANN 9.0 / torch_npu 2.10）

allreduce 延迟底（≤2MB 消息全平坦）与渐近总线带宽：

| world | 延迟底 | 256MB 总线带宽 |
|---|---|---|
| 2 | 146 μs | 37.0 GB/s |
| 4 | 147 μs | 122.0 GB/s |
| 8 | 189 μs | 480.1 GB/s |

单链路 p2p 单向带宽 ~19.6 GB/s（三个 world 一致 = 物理链路天花板）。
代入 Qwen3-8B（hidden 4096、36 层、每层 2 次 allreduce）decode 每步通信税
**~11-12ms 且不随卡数改善**（延迟底不是 hop-count 线性）——对比 bs=1 TPOT ~13ms，
小 batch 下 TP 结构性净负。完整推导见 [docs/cost-model.md](docs/cost-model.md)。

副本对照实测（Qwen3.5-4B，3×910B2 单卡副本 + nginx least_conn）：

| 副本数 | c=128 吞吐 | 扩展效率 |
|---|---|---|
| 1 | 1027 tok/s | 1.00 |
| 2 | 1674 tok/s | 1.63× |
| 3 | 2160 tok/s | 2.10× |

## 复现

需要一台/多台昇腾 NPU 机器（910B 系列实测；其他 CANN 环境未验证）：

```bash
# 单点 allreduce 曲线（2 卡）
torchrun --nproc_per_node=2 benchmarks/hccl_allreduce.py --out allreduce.json

# 全矩阵扫描（allreduce/allgather/reduce_scatter/broadcast + p2p，按卡数依次 mp.spawn）
python3 benchmarks/hccl_sweep.py --worlds 2,4,8 --out sweep.json
```

serving 注入端基准（任何 OpenAI 兼容端点，不依赖 NPU——注入课的主角）：

```bash
python3 benchmarks/bench_openai.py --base-url http://127.0.0.1:8000     --model <model> --concurrency 128 --num-requests 256     --input-tokens 256 --output-tokens 96 --out bench.json
```

实测数据在 `data/`（通信微基准与 serving 实验的策展 JSON 即本文全部表格的原始出处），
脚本合计不到 200 行、无第三方依赖之外的假设——换机器重跑即可校验我们的数字。

## 决策规则速查

| 场景 | 选择 | 依据 |
|---|---|---|
| 模型单卡装得下，batch 小（延迟敏感） | **多副本** | allreduce 落延迟平台区，TP 每步税 ~11ms 起步 |
| 模型单卡装得下，batch 大 | 副本优先，TP 不亏不赚 | 消息 ≥16MB 才出平台区，但副本仍零通信 |
| 模型单卡装不下 | **被迫 TP**（或 PP） | 此时买的是显存不是速度，通信税是入场费 |
| 跨节点（无 RDMA） | **只用副本** | 跨节点延迟底更高（RoCE ~500μs+），方向不变程度更狠 |

细节与边界条件见 [docs/decision-framework.md](docs/decision-framework.md)。

## 边界与诚实声明

- 数字只适用于测量时的硬件（910B1/910B2）、CANN 9.0/torch_npu 2.10 与负载形状；
  换卡换版本请重跑基准，本仓的全部价值就是「可重跑」。
- 只测了 allreduce 族原语；生产 TP 还有 allgather/reduce-scatter 混合
  （成本结构类似、字节数减半，方向性结论不变）。
- 生产引擎（vLLM 等）的 TP 实现有定制优化空间；本仓测的是 HCCL 原语成本下限，
  引擎若用定制 allreduce kernel 可能压缩延迟底——我们鼓励用本仓脚本对比验证。
- 完整测量方法、环境矩阵与已知限制：[docs/evidence.md](docs/evidence.md)。

## 路线图

- **v1（当前）**：昇腾 910B 证据链——两区制成本模型 + 副本/TP 决策框架，自足完整。
- **v2 候选**：跨厂商复现篇——同一 TP 税机制在第二家 NPU 厂商芯片上的独立测量
  （证据已存在，按本仓同样的可复核标准策展中）；以及定制 allreduce 路径的
  引擎层对比（原语成本 vs vLLM 类引擎实际兑现）。

## 许可

MIT（[LICENSE](LICENSE)）。数据与分析欢迎在署名前提下引用。
