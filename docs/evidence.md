# 证据说明：环境、方法与已知限制

## 环境矩阵

| 数据集 | 硬件 | 软件 | 测量时间 |
|---|---|---|---|
| `data/hccl-allreduce-2x910b1.json` | 2×昇腾 910B1（同机 HCCS） | CANN 9.0 / torch_npu 2.10 / torch 2.10 | 2026-11 |
| `data/hccl-sweep-8x910b1.json` | 8×昇腾 910B1（同机） | 同上 | 2026-11 |
| 副本扩展表（decision-framework §1） | 3×昇腾 910B2（跨机、无 RDMA，SSH 隧道 + nginx） | vLLM 0.30.0 + vllm-ascend 0.30.0rc2 | 2026-11-05 |
| 注入端对照（§2） | 4×910B2 同上拓扑 | 同上 + 自研 bench_openai.py 对照 | 2026-11-05 |

注意两组 serving 实验负载形状不同：副本扩展为 random 512in/128out，
注入端扫描为 random 256in/96out——数字不可跨表互代。

跨机数字不可直接互代；跨节点同配置实测差异 ~11%，所有跨节点 A/B 结论应按此误差棒打折。

## 数据文件字典（逐字段口径）

两份 JSON 是不同测量会话的原始产物，**带宽字段的缩放口径不同**，引用前必读：

`data/hccl-allreduce-2x910b1.json`（单点 allreduce 曲线）：
- 键为消息大小标称值；`ms` = 单次 allreduce 毫秒；`elems` = 张量元素数（bf16）
- `GBps_algbw` = payload/t；`GBps_busbw` = NCCL 惯例 busbw = algbw×2(N-1)/N——
  本文件 N=2 时因子为 1，**两列数值相等**（≈单链路口径）
- 物理读法：渐近 18.5 GB/s ≈ 单条 HCCS 链路承载上限（对照 p2p 实测 19.6）

`data/hccl-sweep-8x910b1.json`（全矩阵扫描）：
- 顶层是 3 个 `{world, rank, ops}` 条目（world = 2/4/8）；`ops` 按原语分桶，
  桶内键为字节数字符串，`s` = **微秒**（字段名历史遗留，单位不是秒）
- **`gbps` 口径按原语不同**（脚本原生行为，引用前注意）：
  allreduce = payload×world/t（聚合口径，w2 的 37.0 ≈ 2×单链路 18.5）；
  allgather/reduce_scatter/broadcast/p2p = payload/t（每 rank 速率，无缩放）
- `p2p_send` 的 1MB 条目是 warmup 噪声（首传含建链），读带宽看 16MB 条目

`data/replica-scaling-3x910b2.json`（副本扩展矩阵）：
- `rows[]` 每行一档（replicas×concurrency×round），含 output_tok_per_s、TTFT/TPOT
  mean/p50/p99、wall_s、completed/failed
- `round=clean` 是服务重启后的正式测量；`round=contaminated_first` 是首轮污染对照
  （客户端 CPU 与模型拷贝争抢），保留作为「干净轮纪律」的方法论证据
- n=4 档的 c128 读数（2061 tok/s）后被证实为 vllm bench serve 工具上限，见下一份文件

`data/injection-tool-artifact-4x910b2.json`（注入端工具伪影）：
- `client_count_scan[]`：固定总并发、只变客户端进程数的聚合吞吐，
  聚合口径 = 总输出 token / 最大客户端墙钟（不是各客户端速率相加）；含逐客户端分明细
- `tool_comparison_c128[]`：同集群同负载两工具对照（vllm bench serve vs bench_openai.py）
- 负载形状 random 256in/96out，与副本扩展实验（512in/128out）不同

文档中「总线带宽」列默认引用 sweep 的聚合口径并随文注明。

## 方法要点

- 集合通信基准：bf16/fp32 全 1 张量，warmup ≥8 次，计时 20-50 次取均值，
  `torch.npu.synchronize` 卡墙钟。单进程内 `mp.spawn` 或 `torchrun` 起多 rank。
- allreduce 总线带宽口径 = payload × world / t（近似 bus bw）；其余原语按 payload/t。
- 副本扩展用 random 512in/128out 负载、nginx least_conn 调度；每档为干净轮
  （服务重启后）测量，原始 JSON 存于私有证据档案。

## 已知限制

1. **只覆盖同机 HCCS**。跨节点 RoCE 只做过方向性验证（延迟底更高），未系统测量。
2. **只测原语未测引擎**。vLLM 等引擎的 TP 实现可能走定制 allreduce 路径，
   本仓数字是原语成本下限，不是某个引擎的实测 TPOT 分解。
3. **消息形状简化**。生产 TP 每层是 attn-out + MLP-out 两次 allreduce，
   形状随 batch/并行切分方式变；本仓按 bf16 hidden 4096 典型值算账。
4. 测量时机器池为租用环境且已归还，**无法原机复测**——这是把脚本公开的核心动机：
   任何人手边有昇腾机器都能在 10 分钟内验证或推翻我们的数字。

## 与私有证据档案的关系

本仓是从一个更大的私有实验档案（50+ 实验，含原始日志）中蒸馏的公开件。
原始档案含有机器拓扑等运营细节不公开；本仓的全部公开结论**不依赖**任何未公开数据——
脚本可重跑、数据全在 `data/`、推导全在 `docs/`。serving 实验（副本扩展/注入端）的
数字按逐字段转录策展（2026-12-22，端点与路径剥离），与原始档案逐行核对一致。
若对某个数字存疑，正确做法是重跑基准，而不是索要原始档案。
