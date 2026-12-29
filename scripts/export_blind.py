#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_blind.py - Export answer-free blind test packs under ../datasets_blind/.

Strips all ground-truth answers, solutions, and LiveCodeBench private test cases
so that `codeagent` (or any interactive agent workflow) can safely read the files
without risk of answer leakage. Reuses exact prompt templates from `run_eval.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_eval import DATASET_FILES, build_messages, flatten_messages, load_jsonl  # noqa: E402

KEEP_FIELDS: Dict[str, List[str]] = {
    "aime_24_25": ["id", "dataset", "subset", "year", "problem"],
    "gpqa_diamond_60": ["id", "dataset", "domain", "subdomain", "question", "choices"],
    "livecodebench_60": [
        "id",
        "dataset",
        "title",
        "platform",
        "difficulty",
        "contest_date",
        "question_content",
        "starter_code",
        "test_type",
        "fn_name",
        "public_test_cases",
    ],
    "longbench_v2_40": [
        "id",
        "dataset",
        "domain",
        "sub_domain",
        "difficulty",
        "length_bucket",
        "est_tokens",
        "context",
        "question",
        "choices",
    ],
}

FORBIDDEN_KEYS = {"answer", "solution", "private_test_cases", "original_private_test_count"}


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def export_dataset(ds_name: str, src_dir: Path, out_dir: Path) -> int:
    src_path = src_dir / DATASET_FILES[ds_name]
    rows = load_jsonl(src_path)
    keep = KEEP_FIELDS[ds_name]
    blind_rows: List[Dict[str, Any]] = []
    for item in rows:
        out = {k: item[k] for k in keep if k in item}
        out["prompt"] = flatten_messages(build_messages(ds_name, item))
        leaked = FORBIDDEN_KEYS.intersection(out.keys())
        if leaked:
            raise RuntimeError(f"Leakage detected in {ds_name}/{item.get('id')}: {leaked}")
        blind_rows.append(out)

    out_path = out_dir / f"{ds_name}_blind.jsonl"
    write_jsonl(out_path, blind_rows)
    print(f"[export_blind] {ds_name}: {len(blind_rows)} items -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return len(blind_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export answer-free blind test packs for codeagent.")
    parser.add_argument("--datasets-dir", type=Path, default=ROOT_DIR / "datasets")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "datasets_blind")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for ds_name in DATASET_FILES:
        total += export_dataset(ds_name, args.datasets_dir, args.out_dir)
    print(f"[export_blind] Done! Total blind items={total} in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
