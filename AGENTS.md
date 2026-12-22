# AGENTS.md — tptax

公开研究仓：昇腾 HCCL 通信成本模型与 serving 并行决策框架。

## 维护约定

- 数字必须绑定硬件、软件版本与测量方法（docs/evidence.md 是模板）；新增数据进 `data/`，
  分析进 `docs/`，基准脚本进 `benchmarks/`。
- 本仓的证据纪律：**任何公开结论不依赖未公开数据**。引用数字必须能指到 `data/` 的
  JSON 或可重跑的脚本，不写「内部实验表明」。
- 不并入引擎实现（vLLM 等）的对比 unless 实测；原语成本与引擎实现是两件事，
  混写会误导。
- benchmark 脚本保持零环境假设：不硬编码 IP、主机名、绝对路径。
- 文档用中文；commit 用英文 Conventional Commits 或中文惯例均可，与历史保持一致。
