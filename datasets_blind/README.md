# datasets_blind/ — 无答案盲测题包

本目录由 `scripts/export_blind.py` 自动生成，供内部 `codeagent` 直接读取作答，**已严格剔除所有敏感答案字段**：

- 不包含 `answer`（AIME / GPQA / LongBench-v2 标准答案）
- 不包含 `solution`（AIME 解析）
- 不包含 `private_test_cases`（LiveCodeBench 隐藏判题用例，仅保留 `public_test_cases` 题面示例）

每条记录均附带 `prompt` 字段（与 `scripts/run_eval.py` 模板 100% 一致），`codeagent` 作答完成后可使用 `scripts/grade_predictions.py` 离线对照 `datasets/` 判分。
