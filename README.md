# Model_test_case — DeepSeek-V4.1 量化与上下文退化对比评测套件

纯离线、零重依赖的标准评测套件，用于客观对比：
- **内部量化版 DeepSeek-V4.1（200k 上下文）**
- **外部满血版 DeepSeek-V4.1（1M 上下文）**

涵盖**深度推理（AIME 24/25、GPQA Diamond）**、**复杂编码（LiveCodeBench Med/Hard）**与**长上下文衰减（LongBench-v2 四档长度）**，共 **220 题**，全部支持自动化客观判分与配对统计显著性检验。

## 目录结构

```text
Model_test_case/
├── README.md                  # 快速上手指南（本文件）
├── VERIFICATION_PLAN.md       # 完整验证方案与质疑回应清单（含 codeagent 防作弊规范）
├── config.example.json        # 双模型 codeagent CLI 配置模板（也兼容 backend="openai"）
├── requirements.txt           # CLI 模式仅需标准库；scipy 推荐安装
├── datasets/                  # 含答案与隐藏单测的标准真值库（严禁直接给 codeagent 读取）
│   ├── aime_24_25.jsonl       # 60 题（AIME 2024 + 2025）
│   ├── gpqa_diamond_60.jsonl  # 60 题（按物理/化学/生物分层抽样）
│   ├── livecodebench_60.jsonl # 60 题（近期 30 Medium + 30 Hard，测试用例已解码）
│   ├── longbench_v2_40.jsonl  # 40 题（4 个长度档各 10 题）
│   └── manifest.json          # 数据源、分布统计与校验哈希
├── datasets_blind/            # 无答案盲测题包（可安全喂给 codeagent）
│   ├── README.md
│   ├── aime_24_25_blind.jsonl
│   ├── gpqa_diamond_60_blind.jsonl
│   ├── livecodebench_60_blind.jsonl
│   └── longbench_v2_40_blind.jsonl
├── scripts/
│   ├── build_datasets.py      # 数据集下载与确定性分层抽样脚本（seed=42）
│   ├── export_blind.py        # 导出无答案盲测题包（剥离 answer / solution / private_test_cases）
│   ├── judge_code.py          # LiveCodeBench 隔离 Python 子进程判题器
│   ├── run_eval.py            # 并发双模型评测器（支持 codeagent CLI 与 OpenAI API，断点续跑）
│   ├── grade_predictions.py   # 离线独立判题器（配合自定义 codeagent 批处理使用）
│   └── analyze_report.py      # Bootstrap / McNemar 统计分析与 Markdown 报告生成
└── results/                   # 评测输出目录（按模型分目录保存 JSONL 与汇总报告）
```

## 快速开始（`codeagent` CLI 模式，无需 `api_key`）

### 方式一：直接用 `run_eval.py` 自动调度 `codeagent`（推荐）

#### 1. 配置 `codeagent` 命令模板

复制 `config.example.json` 为 `config.json`，按你们内部 `codeagent` 的真实参数修改 `command_template`、`input_mode`（`stdin` / `file` / `arg`）和 `output_mode`（`text` / `json` / `jsonl_stream`）：

```powershell
Copy-Item config.example.json config.json
```

示例占位符说明：
- `{model}`：模型名（如内部 `deepseek-v4.1-quant-200k` / 外部 `deepseek-v4.1-full-1m`）
- `{prompt_file}`：仅 `input_mode: "file"` 时使用（推荐超长文本 `LongBench-v2` 用 `stdin` 或 `file`）
- `{prompt}`：仅 `input_mode: "arg"` 时使用（不适合超长题）
- `{temperature}` / `{top_p}` / `{max_tokens}`：如果你们 `codeagent` 支持这些 CLI 参数可直接填入
- `isolated_cwd: true`：默认每次调用都在全新空临时目录运行，物理隔离 `datasets/` 防偷看答案

#### 2. 先用 `--test-cli` 花 5 秒验证命令模板

```powershell
python scripts/run_eval.py --config config.json --test-cli
```

确认两个模型均打印 `extracted_answer='42' -> PASS`。

#### 3. 小样本冒烟验证

```powershell
python scripts/run_eval.py --config config.json --limit 2
```

#### 4. 全量评测（支持 Ctrl+C 中断后自动断点续跑）

```powershell
python scripts/run_eval.py --config config.json
```

#### 5. 一键生成统计对比报告

```powershell
python scripts/analyze_report.py --results-dir results --external external --internal internal
```

---

### 方式二：盲测题包 + 自有脚本 + 离线判分

如果你更习惯用自己现有的 shell/Python 循环调 `codeagent`，可以直接读取 `datasets_blind/*_blind.jsonl` 的 `prompt` 字段，把原始输出保存为 JSONL（每行至少包含 `{"id": "...", "sample_idx": 0, "response": "..."}`，也可附带 `reasoning`、`finish_reason`、`completion_tokens`、`error_type`），然后离线打分出报告：

```powershell
# 单数据集判分
python scripts/grade_predictions.py --model-key internal --dataset aime_24_25 --input my_internal_aime.jsonl --output-dir results

# 或整目录批量判分（目录下放 <dataset>.jsonl）
python scripts/grade_predictions.py --model-key internal --input-dir my_preds/internal --output-dir results
python scripts/grade_predictions.py --model-key external --input-dir my_preds/external --output-dir results

# 生成对比报告 -> results/COMPARISON_REPORT.md
python scripts/analyze_report.py --results-dir results --external external --internal internal
```

---

> 如将来需要直连 OpenAI 兼容网关，只需在 `config.json` 中把对应模型的 `"backend"` 改为 `"openai"` 并填入 `base_url` / `api_key_env`，`pip install openai` 即可切换。

生成的报告位于 `results/COMPARISON_REPORT.md`，包含：
1. 核心结论摘要
2. 准确率、Δ、95% Bootstrap CI、Bootstrap p-value 与 exact McNemar p-value
3. 量化病理副指标（截断率、复读崩溃率、超长报错率、Token 膨胀率）
4. LongBench-v2 四档长度衰减表与 Mermaid 折线图
5. Top-5 高对比坏例（Case Studies）

## 安全说明

`scripts/judge_code.py` 在独立临时目录、受限环境变量与单测超时（默认 5s）下通过 `python -I` 子进程执行模型生成的 LiveCodeBench 代码。若需在内网生产宿主机上运行不可信代码，建议进一步置于容器或隔离虚拟机中执行。
