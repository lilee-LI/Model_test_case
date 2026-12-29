#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
grade_predictions.py - Standalone offline grader for predictions produced by
your own `codeagent` loop or interactive workflow against `datasets_blind/*.jsonl`.

Input JSONL format (flexible field aliases):
  {
    "id": "aime2024_01",
    "sample_idx": 0,              # optional, default 0
    "response": "...",            # aliases: output / content / prediction_text / raw_content
    "reasoning": "...",           # optional, aliases: reasoning_content / thinking
    "finish_reason": "stop",      # optional
    "completion_tokens": 1234,    # optional (estimated if omitted)
    "prompt_tokens": 300,         # optional
    "reasoning_tokens": 0,        # optional
    "latency_sec": 0.0,           # optional
    "error_type": null,           # optional (e.g. "context_length_exceeded")
    "error_message": null         # optional
  }

Writes standard `results/<model_key>/<dataset>.jsonl` compatible with `scripts/analyze_report.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_eval import (  # noqa: E402
    DATASET_FILES,
    build_result_record,
    estimate_tokens,
    load_jsonl,
)


def _pick_str(row: Dict[str, Any], keys: List[str]) -> str:
    for k in keys:
        v = row.get(k)
        if v is not None and str(v) != "":
            return str(v)
    return ""


def grade_file(
    model_key: str,
    model_name: str,
    dataset_name: str,
    input_path: Path,
    datasets_dir: Path,
    output_dir: Path,
    code_timeout: float,
) -> Path:
    gold_items = {str(x["id"]): x for x in load_jsonl(datasets_dir / DATASET_FILES[dataset_name])}
    preds = load_jsonl(input_path)
    out_path = output_dir / model_key / f"{dataset_name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    graded: List[Dict[str, Any]] = []
    skipped = 0
    ok_cnt = 0
    for row in preds:
        qid = str(row.get("id") or "")
        if qid not in gold_items:
            skipped += 1
            continue
        item = gold_items[qid]
        raw_content = _pick_str(row, ["response", "output", "content", "prediction_text", "raw_content"])
        reasoning_field = _pick_str(row, ["reasoning", "reasoning_content", "thinking"])
        err_type = row.get("error_type") or None
        err_msg = row.get("error_message") or None
        comp_tok = int(row.get("completion_tokens") or 0)
        prompt_tok = int(row.get("prompt_tokens") or 0)
        reason_tok = int(row.get("reasoning_tokens") or 0)
        tokens_est = comp_tok == 0 and bool(raw_content or reasoning_field)
        if tokens_est:
            comp_tok = estimate_tokens(raw_content + "\n" + reasoning_field)

        res = {
            "ok": err_type is None,
            "raw_content": raw_content,
            "reasoning_field": reasoning_field,
            "finish_reason": str(row.get("finish_reason") or ("error" if err_type else "stop")),
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "reasoning_tokens": reason_tok,
            "tokens_estimated": tokens_est,
            "latency_sec": float(row.get("latency_sec") or 0.0),
            "error_type": err_type,
            "error_message": err_msg,
        }
        rec = build_result_record(
            model_key=model_key,
            model_name=model_name,
            dataset_name=dataset_name,
            item=item,
            sample_idx=int(row.get("sample_idx", 0) or 0),
            res=res,
            code_timeout=code_timeout,
        )
        graded.append(rec)
        if rec["is_correct"]:
            ok_cnt += 1

    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in graded:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    acc = (ok_cnt / len(graded) * 100.0) if graded else 0.0
    print(
        f"[grade_predictions] {model_key}/{dataset_name}: graded={len(graded)}, "
        f"skipped={skipped}, acc={acc:.2f}% -> {out_path}"
    )
    return out_path


def _infer_dataset_file(input_dir: Path, ds_name: str) -> Optional[Path]:
    candidates = [
        input_dir / f"{ds_name}.jsonl",
        input_dir / f"{ds_name}_preds.jsonl",
        input_dir / f"{ds_name}_blind_preds.jsonl",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Grade raw codeagent prediction JSONL files offline.")
    parser.add_argument("--model-key", required=True, help="Output model key (e.g. internal or external)")
    parser.add_argument("--model-name", default="", help="Optional display model name")
    parser.add_argument("--dataset", choices=list(DATASET_FILES.keys()), help="Single dataset name")
    parser.add_argument("--input", type=Path, help="Single input raw prediction JSONL path")
    parser.add_argument("--input-dir", type=Path, help="Batch mode directory containing <dataset>.jsonl files")
    parser.add_argument("--datasets-dir", type=Path, default=ROOT_DIR / "datasets")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "results")
    parser.add_argument("--code-timeout", type=float, default=5.0)
    args = parser.parse_args()

    model_name = args.model_name or args.model_key
    if args.input_dir:
        found = 0
        for ds_name in DATASET_FILES:
            p = _infer_dataset_file(args.input_dir, ds_name)
            if p is not None:
                found += 1
                grade_file(args.model_key, model_name, ds_name, p, args.datasets_dir, args.output_dir, args.code_timeout)
        if found == 0:
            raise SystemExit(f"No matching dataset prediction JSONLs found in {args.input_dir}")
        return 0

    if not args.dataset or not args.input:
        raise SystemExit("Provide either (--dataset and --input) OR --input-dir.")

    grade_file(
        args.model_key,
        model_name,
        args.dataset,
        args.input,
        args.datasets_dir,
        args.output_dir,
        args.code_timeout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
