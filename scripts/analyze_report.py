#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_report.py - Statistical comparison & Markdown report generator for
DeepSeek-V4.1 (Internal 200k Quantized vs External 1M Full Precision).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_ORDER = ["aime_24_25", "gpqa_diamond_60", "livecodebench_60", "longbench_v2_40"]
DATASET_LABELS = {
    "aime_24_25": "AIME 2024+2025 (60)",
    "gpqa_diamond_60": "GPQA Diamond (60)",
    "livecodebench_60": "LiveCodeBench Med/Hard (60)",
    "longbench_v2_40": "LongBench-v2 (40)",
}
BUCKET_ORDER = ["<32k", "32k-128k", "128k-200k", ">200k"]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                try:
                    rows.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
    return rows


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def std(xs: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def paired_bootstrap_test(
    diffs: List[float],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> Tuple[float, float, float, float]:
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0, 1.0
    obs = mean(diffs)
    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    ci_low = boot_means[int(0.025 * n_resamples)]
    ci_high = boot_means[int(0.975 * n_resamples) - 1]
    le_zero = sum(1 for x in boot_means if x <= 0.0)
    ge_zero = sum(1 for x in boot_means if x >= 0.0)
    p_val = min(1.0, 2.0 * min(le_zero, ge_zero) / n_resamples)
    return obs, ci_low, ci_high, p_val


def mcnemar_exact_test(ext_wins: int, int_wins: int) -> float:
    n = ext_wins + int_wins
    if n == 0:
        return 1.0
    k = min(ext_wins, int_wins)
    try:
        from scipy.stats import binomtest  # noqa: PLC0415

        return float(binomtest(k, n, 0.5, alternative="two-sided").pvalue)
    except Exception:
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
        return min(1.0, 2.0 * tail)


def format_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return f"{p:.4f}"


def sig_badge(p: float, delta: float) -> str:
    if delta < 0 and p < 0.01:
        return "显著退化 (**)"
    if delta < 0 and p < 0.05:
        return "显著退化 (*)"
    if delta < 0 and p < 0.10:
        return "边缘退化 (†)"
    if delta > 0 and p < 0.05:
        return "内部更优 (*)"
    return "无显著差异"


def group_by_id(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        out[str(r["id"])].append(r)
    return out


def compute_dataset_stats(
    ext_rows: List[Dict[str, Any]],
    int_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    ext_by_id = group_by_id(ext_rows)
    int_by_id = group_by_id(int_rows)
    shared_ids = sorted(set(ext_by_id.keys()) & set(int_by_id.keys()))

    ext_q_scores = [mean([1.0 if r["is_correct"] else 0.0 for r in ext_by_id[qid]]) for qid in shared_ids]
    int_q_scores = [mean([1.0 if r["is_correct"] else 0.0 for r in int_by_id[qid]]) for qid in shared_ids]
    diffs = [i - e for i, e in zip(int_q_scores, ext_q_scores)]

    ext_acc = mean(ext_q_scores)
    int_acc = mean(int_q_scores)
    obs_diff, ci_lo, ci_hi, p_boot = paired_bootstrap_test(diffs)

    ext_wins = 0
    int_wins = 0
    for e_s, i_s in zip(ext_q_scores, int_q_scores):
        if e_s > i_s:
            ext_wins += 1
        elif i_s > e_s:
            int_wins += 1
    p_mcnemar = mcnemar_exact_test(ext_wins, int_wins)

    ext_s = [r for qid in shared_ids for r in ext_by_id[qid]]
    int_s = [r for qid in shared_ids for r in int_by_id[qid]]

    def _path(samples: List[Dict[str, Any]]) -> Dict[str, float]:
        n = len(samples) or 1
        toks = [float(r.get("completion_tokens", 0) or 0) for r in samples if not r.get("error_type")]
        rtoks = [float(r.get("reasoning_tokens", 0) or 0) for r in samples if not r.get("error_type")]
        return {
            "n_samples": len(samples),
            "trunc_rate": sum(1 for r in samples if r.get("is_truncated")) / n,
            "rep_rate": sum(1 for r in samples if r.get("is_repetition_collapse")) / n,
            "ctx_err_rate": sum(1 for r in samples if r.get("error_type") == "context_length_exceeded") / n,
            "other_err_rate": sum(
                1 for r in samples if r.get("error_type") and r.get("error_type") != "context_length_exceeded"
            )
            / n,
            "mean_comp_tok": mean(toks),
            "mean_reason_tok": mean(rtoks),
        }

    def _sample_idx_std(by_id: Dict[str, List[Dict[str, Any]]]) -> float:
        by_idx: Dict[int, List[float]] = defaultdict(list)
        for qid in shared_ids:
            for r in by_id[qid]:
                by_idx[int(r.get("sample_idx", 0))].append(1.0 if r["is_correct"] else 0.0)
        if len(by_idx) <= 1:
            return 0.0
        return std([mean(v) for v in by_idx.values()])

    rel_drop = ((int_acc - ext_acc) / ext_acc * 100.0) if ext_acc > 0 else 0.0
    return {
        "n_questions": len(shared_ids),
        "ext_acc": ext_acc,
        "int_acc": int_acc,
        "ext_std": _sample_idx_std(ext_by_id),
        "int_std": _sample_idx_std(int_by_id),
        "delta": obs_diff,
        "rel_drop_pct": rel_drop,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_boot": p_boot,
        "ext_wins": ext_wins,
        "int_wins": int_wins,
        "p_mcnemar": p_mcnemar,
        "ext_path": _path(ext_s),
        "int_path": _path(int_s),
        "ext_by_id": ext_by_id,
        "int_by_id": int_by_id,
        "shared_ids": shared_ids,
    }


def collect_case_studies(all_stats: Dict[str, Dict[str, Any]], max_cases: int = 5) -> List[Dict[str, Any]]:
    candidates: List[Tuple[int, str, str, Dict[str, Any], Dict[str, Any]]] = []
    for ds_name, st in all_stats.items():
        for qid in st["shared_ids"]:
            e_list = st["ext_by_id"][qid]
            i_list = st["int_by_id"][qid]
            e_rate = mean([1.0 if r["is_correct"] else 0.0 for r in e_list])
            i_rate = mean([1.0 if r["is_correct"] else 0.0 for r in i_list])
            if e_rate > i_rate:
                e_rep = next((r for r in e_list if r["is_correct"]), e_list[0])
                i_rep = next((r for r in i_list if not r["is_correct"]), i_list[0])
                pri = 0
                if i_rep.get("is_repetition_collapse"):
                    pri += 4
                if i_rep.get("is_truncated"):
                    pri += 3
                if i_rep.get("error_type") == "context_length_exceeded":
                    pri += 2
                pri += int(round((e_rate - i_rate) * 5))
                candidates.append((pri, ds_name, qid, e_rep, i_rep))

    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
    chosen: List[Dict[str, Any]] = []
    ds_counts: Dict[str, int] = defaultdict(int)
    for _, ds_name, qid, e_rep, i_rep in candidates:
        if len(chosen) >= max_cases:
            break
        if ds_counts[ds_name] >= 2:
            continue
        chosen.append({"dataset": ds_name, "id": qid, "ext": e_rep, "int": i_rep})
        ds_counts[ds_name] += 1
    return chosen


def generate_report(
    results_dir: Path,
    external_key: str,
    internal_key: str,
    out_path: Path,
) -> str:
    all_stats: Dict[str, Dict[str, Any]] = {}
    for ds_name in DATASET_ORDER:
        ext_rows = load_jsonl(results_dir / external_key / f"{ds_name}.jsonl")
        int_rows = load_jsonl(results_dir / internal_key / f"{ds_name}.jsonl")
        if ext_rows and int_rows:
            all_stats[ds_name] = compute_dataset_stats(ext_rows, int_rows)

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: List[str] = [
        "# DeepSeek-V4.1 量化与上下文退化对比评测报告",
        "",
        f"> **生成时间**：{now_str}  ",
        f"> **对照组（外部满血版 1M）**：`{external_key}`  ",
        f"> **实验组（内部量化版 200k）**：`{internal_key}`",
        "",
    ]

    if not all_stats:
        lines.append("未找到匹配的成对评测结果文件（请先运行 `scripts/run_eval.py`）。")
        text = "\n".join(lines) + "\n"
        out_path.write_text(text, encoding="utf-8")
        return text

    deltas = [st["delta"] for st in all_stats.values()]
    avg_delta = mean(deltas)
    sig_datasets = [
        DATASET_LABELS.get(k, k)
        for k, st in all_stats.items()
        if st["delta"] < 0 and (st["p_boot"] < 0.05 or st["p_mcnemar"] < 0.05)
    ]
    lines.extend(
        [
            "## 一、核心结论摘要",
            "",
            f"- 已完成 **{len(all_stats)}** 个基准集的配对统计检验，内部量化版相对外部满血版的宏平均绝对差值为 **{avg_delta:+.2%}**。",
            f"- 达到统计显著退化（p < 0.05）的基准集：{', '.join(sig_datasets) if sig_datasets else '暂无（建议增大样本量或检查配置）'}。",
            "",
            "## 二、核心准确率与显著性对比",
            "",
            "| 基准集 | 题数 | 外部满血版 (1M) | 内部量化版 (200k) | 绝对差值 Δ | 相对变化 | 95% Bootstrap CI | Bootstrap p | McNemar p (外胜/内胜) | 判定 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :--- |",
        ]
    )
    for ds_name in DATASET_ORDER:
        if ds_name not in all_stats:
            continue
        st = all_stats[ds_name]
        e_str = f"{st['ext_acc']:.2%}" + (f" ± {st['ext_std']:.2%}" if st["ext_std"] > 0 else "")
        i_str = f"{st['int_acc']:.2%}" + (f" ± {st['int_std']:.2%}" if st["int_std"] > 0 else "")
        p_best = min(st["p_boot"], st["p_mcnemar"])
        lines.append(
            f"| {DATASET_LABELS.get(ds_name, ds_name)} | {st['n_questions']} | {e_str} | {i_str} | "
            f"**{st['delta']:+.2%}** | {st['rel_drop_pct']:+.1f}% | "
            f"[{st['ci_lo']:+.2%}, {st['ci_hi']:+.2%}] | {format_p(st['p_boot'])} | "
            f"{format_p(st['p_mcnemar'])} ({st['ext_wins']}/{st['int_wins']}) | {sig_badge(p_best, st['delta'])} |"
        )

    lines.extend(
        [
            "",
            "## 三、量化病理指标对比（铁证副指标）",
            "",
            "| 基准集 | 截断率 (外 / 内) | 复读崩溃率 (外 / 内) | 超长报错率 (外 / 内) | 均输出 Tokens (外 / 内) | Token 膨胀率 |",
            "| :--- | :---: | :---: | :---: | :---: | ---: |",
        ]
    )
    for ds_name in DATASET_ORDER:
        if ds_name not in all_stats:
            continue
        st = all_stats[ds_name]
        ep, ip = st["ext_path"], st["int_path"]
        overhead = (
            ((ip["mean_comp_tok"] - ep["mean_comp_tok"]) / ep["mean_comp_tok"] * 100.0)
            if ep["mean_comp_tok"] > 0
            else 0.0
        )
        lines.append(
            f"| {DATASET_LABELS.get(ds_name, ds_name)} | "
            f"{ep['trunc_rate']:.1%} / {ip['trunc_rate']:.1%} | "
            f"{ep['rep_rate']:.1%} / {ip['rep_rate']:.1%} | "
            f"{ep['ctx_err_rate']:.1%} / {ip['ctx_err_rate']:.1%} | "
            f"{ep['mean_comp_tok']:.0f} / {ip['mean_comp_tok']:.0f} | "
            f"{overhead:+.1f}% |"
        )

    if "longbench_v2_40" in all_stats:
        lb = all_stats["longbench_v2_40"]
        lines.extend(
            [
                "",
                "## 四、LongBench-v2 上下文长度衰减曲线",
                "",
                "| 长度档位 | 题数 | 外部满血版 (1M) | 内部量化版 (200k) | 差值 Δ | 内部超长报错率 |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        chart_ext: List[float] = []
        chart_int: List[float] = []
        chart_labels: List[str] = []
        for bkt in BUCKET_ORDER:
            b_ids = [
                qid
                for qid in lb["shared_ids"]
                if lb["ext_by_id"][qid][0].get("metadata", {}).get("length_bucket") == bkt
            ]
            if not b_ids:
                continue
            e_acc = mean([mean([1.0 if r["is_correct"] else 0.0 for r in lb["ext_by_id"][q]]) for q in b_ids])
            i_acc = mean([mean([1.0 if r["is_correct"] else 0.0 for r in lb["int_by_id"][q]]) for q in b_ids])
            i_ctx = mean(
                [
                    1.0 if any(r.get("error_type") == "context_length_exceeded" for r in lb["int_by_id"][q]) else 0.0
                    for q in b_ids
                ]
            )
            lines.append(
                f"| `{bkt}` | {len(b_ids)} | {e_acc:.1%} | {i_acc:.1%} | **{i_acc - e_acc:+.1%}** | {i_ctx:.1%} |"
            )
            chart_labels.append(f'"{bkt}"')
            chart_ext.append(round(e_acc * 100, 1))
            chart_int.append(round(i_acc * 100, 1))

        if chart_labels:
            lines.extend(
                [
                    "",
                    "```mermaid",
                    "xychart-beta",
                    '    title "LongBench-v2 准确率随上下文长度衰减 (%)"',
                    f"    x-axis [{', '.join(chart_labels)}]",
                    '    y-axis "准确率 (%)" 0 --> 100',
                    f"    line [{', '.join(str(x) for x in chart_ext)}]",
                    f"    line [{', '.join(str(x) for x in chart_int)}]",
                    "```",
                    "",
                    "> *折线说明：第一条为外部满血版 (1M)，第二条为内部量化版 (200k)。*",
                ]
            )

    cases = collect_case_studies(all_stats, max_cases=5)
    lines.extend(["", "## 五、典型高对比坏例（Case Studies）", ""])
    if not cases:
        lines.append("当前结果中未检测到外部通过而内部失败的样本。")
    else:
        for idx, c in enumerate(cases, start=1):
            e, i = c["ext"], c["int"]
            tags = []
            if i.get("error_type") == "context_length_exceeded":
                tags.append("超长溢出")
            elif i.get("error_type"):
                tags.append(f"报错:{i['error_type']}")
            if i.get("is_truncated"):
                tags.append("思维链截断")
            if i.get("is_repetition_collapse"):
                tags.append(f"复读崩溃({i.get('repetition_reason', '')})")
            if not tags:
                tags.append("答案错误")
            lines.extend(
                [
                    f"### 坏例 {idx}：`{c['dataset']}` / `{c['id']}` — {'、'.join(tags)}",
                    f"- **外部满血版**：正确 (`pred={str(e.get('prediction'))[:80]}`, `tokens={e.get('completion_tokens')}`, `finish={e.get('finish_reason')}`)",
                    f"- **内部量化版**：失败 (`pred={str(i.get('prediction'))[:80]}`, `tokens={i.get('completion_tokens')}`, `finish={i.get('finish_reason')}`)",
                ]
            )
            if i.get("error_message"):
                lines.append(f"- **内部报错信息**：`{i['error_message'][:220]}`")
            elif i.get("thinking_excerpt"):
                lines.append(f"- **内部思维链尾部摘录**：`{i['thinking_excerpt'].replace(chr(10), ' ')[:240]}`")
            lines.append("")

    text = "\n".join(lines).rstrip() + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze paired evaluation JSONL results into Markdown report.")
    parser.add_argument("--results-dir", type=Path, default=ROOT_DIR / "results", help="Results directory")
    parser.add_argument("--external", default="external", help="Subdirectory key for full-precision external model")
    parser.add_argument("--internal", default="internal", help="Subdirectory key for quantized internal model")
    parser.add_argument("--output", type=Path, default=None, help="Output Markdown path")
    args = parser.parse_args()

    out_path = args.output or (args.results_dir / "COMPARISON_REPORT.md")
    generate_report(args.results_dir, args.external, args.internal, out_path)
    print(f"[analyze_report] Generated -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
