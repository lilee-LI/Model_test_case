# results/ — 评测结果输出目录

运行 `scripts/run_eval.py` 与 `scripts/analyze_report.py` 后，此目录会生成：

- `<model_key>/<dataset>.jsonl`：逐条追加写入的详细评测记录（含预测、正误、截断标记、复读崩溃检测、Token 消耗、耗时、思维链尾部摘录）。
- `COMPARISON_REPORT.md`：双模型配对统计检验对比报告（含显著性 p-value、病理副指标、LongBench-v2 衰减折线图与高对比坏例）。
