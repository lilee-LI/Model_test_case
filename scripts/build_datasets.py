#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_datasets.py - Deterministically download and stratify the 220-item
quantization degradation benchmark suite for DeepSeek-V4.1 (200k quantized vs 1M full).

Datasets produced under ../datasets/:
  1. aime_24_25.jsonl        (60 items: 30 AIME 2024 + 30 AIME 2025)
  2. gpqa_diamond_60.jsonl   (60 items: stratified by High-level Domain, choices shuffled)
  3. livecodebench_60.jsonl  (60 items: 30 Medium + 30 Hard from recent releases, tests decoded)
  4. longbench_v2_40.jsonl   (40 items: 10 per length bucket <32k / 32k-128k / 128k-200k / >200k)
  5. manifest.json           (checksums, source metadata, distributions, sizes)

Supports ModelScope (modelscope.cn), HF-Mirror (hf-mirror.com), and HuggingFace (huggingface.co)
fallbacks with pure HTTP + stdlib/pandas (no heavy `datasets` package required).
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import pickle
import random
import re
import sys
import urllib.parse
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests

SEED = 42
TIMEOUT = 60
STREAM_TIMEOUT = 180
MAX_SINGLE_TEST_CHARS = 500_000
MAX_PRIVATE_TESTS = 20

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = ROOT_DIR / "datasets"

SESSION = requests.Session()
SESSION.headers.update(
    {
        "User-Agent": "ModelTestCaseBuilder/1.0 (+python-requests)",
        "Accept": "*/*",
    }
)

DIRECT_SESSION = requests.Session()
DIRECT_SESSION.trust_env = False
DIRECT_SESSION.headers.update(
    {
        "User-Agent": "ModelTestCaseBuilder/1.0 (+python-requests)",
        "Accept": "*/*",
    }
)


def log(msg: str) -> None:
    print(f"[build_datasets] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _stream_get(session: requests.Session, url: str, timeout: int, max_bytes: Optional[int]) -> bytes:
    resp = session.get(url, timeout=timeout, stream=True, allow_redirects=True)
    resp.raise_for_status()
    chunks: List[bytes] = []
    total = 0
    for chunk in resp.iter_content(chunk_size=1 << 16):
        if not chunk:
            continue
        chunks.append(chunk)
        total += len(chunk)
        if max_bytes is not None and total > max_bytes:
            raise ValueError(f"Response exceeded max_bytes={max_bytes} for {url}")
    return b"".join(chunks)


def http_get_bytes(url: str, timeout: int = TIMEOUT, max_bytes: Optional[int] = None) -> bytes:
    log(f"GET {url}")
    try:
        return _stream_get(SESSION, url, timeout=timeout, max_bytes=max_bytes)
    except (requests.exceptions.ProxyError, requests.exceptions.ConnectionError) as exc:
        log(f"  default session failed ({type(exc).__name__}), retrying direct (trust_env=False)...")
        return _stream_get(DIRECT_SESSION, url, timeout=timeout, max_bytes=max_bytes)


def http_get_json(url: str, timeout: int = TIMEOUT) -> Any:
    raw = http_get_bytes(url, timeout=timeout)
    return json.loads(raw.decode("utf-8-sig"))


def parse_jsonl_bytes(raw: bytes) -> List[Dict[str, Any]]:
    text = raw.decode("utf-8-sig")
    rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        rows.append(json.loads(s))
    return rows


def parse_json_or_jsonl_bytes(raw: bytes) -> List[Dict[str, Any]]:
    text = raw.decode("utf-8-sig").strip()
    if not text:
        return []
    if text[0] == "[":
        data = json.loads(text)
        if isinstance(data, list):
            return data
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("data", "rows", "items"):
                if isinstance(data.get(key), list):
                    return data[key]
            return [data]
    except json.JSONDecodeError:
        pass
    return parse_jsonl_bytes(raw)


def parse_csv_bytes(raw: bytes) -> List[Dict[str, Any]]:
    # Raise CSV field size limit safely for long questions
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit = int(limit / 10)
    text = raw.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    return [dict(r) for r in reader]


def parse_parquet_bytes(raw: bytes) -> List[Dict[str, Any]]:
    import pandas as pd  # noqa: PLC0415

    df = pd.read_parquet(io.BytesIO(raw))
    records = df.to_dict(orient="records")
    # Convert numpy types/timestamps to pure JSON-serializable values
    return json.loads(json.dumps(records, default=_json_default))


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    if isinstance(obj, (bytes, bytearray)):
        return obj.decode("utf-8", errors="replace")
    return str(obj)


def hf_list_files(host: str, repo_id: str) -> List[str]:
    url = f"{host}/api/datasets/{repo_id}/tree/main?recursive=true"
    try:
        data = http_get_json(url, timeout=30)
        if isinstance(data, list):
            return [item["path"] for item in data if item.get("type") == "file" and "path" in item]
    except Exception as exc:
        log(f"  tree listing failed for {host}/{repo_id}: {exc}")
    # Fallback to dataset metadata siblings
    try:
        meta = http_get_json(f"{host}/api/datasets/{repo_id}", timeout=30)
        siblings = meta.get("siblings", []) if isinstance(meta, dict) else []
        return [s["rfilename"] for s in siblings if "rfilename" in s]
    except Exception as exc:
        log(f"  metadata listing failed for {host}/{repo_id}: {exc}")
        return []


def ms_list_files(repo_id: str) -> List[str]:
    url = f"https://www.modelscope.cn/api/v1/datasets/{repo_id}/repo/files?Recursive=true"
    try:
        data = http_get_json(url, timeout=30)
        files = data.get("Data", {}).get("Files", []) if isinstance(data, dict) else []
        return [f["Path"] for f in files if f.get("Type") == "blob" and "Path" in f]
    except Exception as exc:
        log(f"  modelscope listing failed for {repo_id}: {exc}")
        return []


def ms_download_url(repo_id: str, filepath: str) -> str:
    quoted = urllib.parse.quote(filepath, safe="")
    return f"https://www.modelscope.cn/api/v1/datasets/{repo_id}/repo?Revision=master&FilePath={quoted}"


def hf_download_url(host: str, repo_id: str, filepath: str) -> str:
    quoted = urllib.parse.quote(filepath, safe="/")
    return f"{host}/datasets/{repo_id}/resolve/main/{quoted}"


def fetch_first_working_table(
    candidates: List[Tuple[str, str, str, Optional[List[str]]]],
    file_predicate,
    parser_hint: Optional[str] = None,
    stream_timeout: int = STREAM_TIMEOUT,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    candidates: list of (provider, base_host, repo_id, explicit_files_or_None)
      provider in {"modelscope", "hf"}
    Returns (rows, source_description).
    """
    errors: List[str] = []
    for provider, host, repo_id, explicit_files in candidates:
        try:
            if explicit_files:
                files = explicit_files
            elif provider == "modelscope":
                files = ms_list_files(repo_id)
            else:
                files = hf_list_files(host, repo_id)

            matched = [p for p in files if file_predicate(p)]
            if not matched:
                errors.append(f"{provider}:{repo_id} (no matching files in {len(files)} entries)")
                continue

            # Sort deterministically, preferring jsonl/json/csv over parquet when equal
            def _rank(p: str) -> Tuple[int, str]:
                pl = p.lower()
                if pl.endswith(".jsonl"):
                    return (0, p)
                if pl.endswith(".json"):
                    return (1, p)
                if pl.endswith(".csv"):
                    return (2, p)
                if pl.endswith(".parquet"):
                    return (3, p)
                return (9, p)

            matched.sort(key=_rank)
            chosen = matched[0]
            url = (
                ms_download_url(repo_id, chosen)
                if provider == "modelscope"
                else hf_download_url(host, repo_id, chosen)
            )
            raw = http_get_bytes(url, timeout=stream_timeout)
            rows = _parse_by_ext(raw, chosen, parser_hint)
            if not rows:
                errors.append(f"{url} (parsed 0 rows)")
                continue
            return rows, f"{repo_id}/{chosen} ({url})"
        except Exception as exc:
            errors.append(f"{provider}:{host}:{repo_id} -> {type(exc).__name__}: {exc}")
            log(f"  candidate failed: {errors[-1]}")
    raise RuntimeError("All dataset candidates failed:\n  - " + "\n  - ".join(errors))


def _parse_by_ext(raw: bytes, filename: str, hint: Optional[str] = None) -> List[Dict[str, Any]]:
    ext = (hint or Path(filename).suffix).lower().lstrip(".")
    if ext == "jsonl":
        return parse_jsonl_bytes(raw)
    if ext == "json":
        return parse_json_or_jsonl_bytes(raw)
    if ext == "csv":
        return parse_csv_bytes(raw)
    if ext == "parquet":
        return parse_parquet_bytes(raw)
    return parse_json_or_jsonl_bytes(raw)


def normalize_int_answer(val: Any) -> str:
    s = str(val).strip()
    m = re.search(r"-?\d+", s)
    if not m:
        return s
    return str(int(m.group(0)))


# ---------------------------------------------------------------------------
# 1. AIME 2024 + 2025 (60 items)
# ---------------------------------------------------------------------------
def build_aime(out_dir: Path) -> Dict[str, Any]:
    log("=== Building AIME 2024 + 2025 (60 items) ===")

    # AIME 2024 (30 items) — prefer non-parquet CSV/JSONL sources first
    aime24_candidates = [
        ("hf", "https://hf-mirror.com", "lchen001/AIME2024", ["AIME2024.csv"]),
        ("hf", "https://huggingface.co", "lchen001/AIME2024", ["AIME2024.csv"]),
        ("hf", "https://hf-mirror.com", "di-zhang-fdu/AIME_1983_2024", ["AIME_Dataset_1983_2024.csv"]),
        ("hf", "https://hf-mirror.com", "Maxwell-Jia/AIME_2024", None),
        ("hf", "https://huggingface.co", "Maxwell-Jia/AIME_2024", None),
    ]
    raw_24, src_24 = fetch_first_working_table(
        aime24_candidates,
        lambda p: p.lower().endswith((".csv", ".jsonl", ".json"))
        and "readme" not in p.lower()
        and "dataset_infos" not in p.lower(),
    )
    # If dataset spans multiple years (e.g. AIME_1983_2024), filter to 2024
    filtered_24 = [r for r in raw_24 if str(r.get("Year") or r.get("year") or "2024").strip() == "2024"]
    if len(filtered_24) == 30:
        raw_24 = filtered_24
    items_24: List[Dict[str, Any]] = []
    for idx, r in enumerate(raw_24):
        prob = r.get("Problem") or r.get("problem") or r.get("Question") or r.get("question") or ""
        ans = r.get("Answer") if r.get("Answer") is not None else r.get("answer")
        rid = r.get("ID") or r.get("id") or f"2024-{r.get('Part', '')}-{idx + 1}"
        if not str(prob).strip() or ans is None:
            continue
        part = str(r.get("Part") or r.get("part") or ("I" if idx < 15 else "II")).strip()
        items_24.append(
            {
                "id": f"aime2024_{idx + 1:02d}",
                "source_id": str(rid),
                "dataset": "aime_24_25",
                "subset": f"aime2024_{part}" if part in ("I", "II") else "aime2024",
                "year": 2024,
                "problem": str(prob).strip(),
                "answer": normalize_int_answer(ans),
                "solution": str(r.get("Solution") or r.get("solution") or "").strip(),
            }
        )
    if len(items_24) != 30:
        raise RuntimeError(f"Expected 30 AIME 2024 problems, got {len(items_24)} from {src_24}")

    # AIME 2025 (30 items: sometimes split into part I & II files)
    items_25, src_25 = _fetch_aime25()
    if len(items_25) != 30:
        raise RuntimeError(f"Expected 30 AIME 2025 problems, got {len(items_25)} from {src_25}")

    all_items = items_24 + items_25
    out_path = out_dir / "aime_24_25.jsonl"
    write_jsonl(out_path, all_items)
    log(f"Wrote {len(all_items)} items -> {out_path}")
    return {
        "file": out_path.name,
        "count": len(all_items),
        "sources": {"aime2024": src_24, "aime2025": src_25},
        "distribution": dict(Counter(x["subset"] for x in all_items)),
        "size_bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
    }


def _fetch_aime25() -> Tuple[List[Dict[str, Any]], str]:
    errors: List[str] = []
    sources = [
        ("hf", "https://hf-mirror.com", "opencompass/AIME2025", ["aime2025-I.jsonl", "aime2025-II.jsonl"]),
        ("hf", "https://hf-mirror.com", "math-ai/aime25", ["test.jsonl"]),
        ("modelscope", "https://www.modelscope.cn", "evalscope/aime25", None),
        ("hf", "https://huggingface.co", "opencompass/AIME2025", ["aime2025-I.jsonl", "aime2025-II.jsonl"]),
        ("hf", "https://huggingface.co", "math-ai/aime25", ["test.jsonl"]),
    ]
    for provider, host, repo_id, explicit in sources:
        try:
            if explicit:
                files = explicit
            elif provider == "modelscope":
                files = [
                    p
                    for p in ms_list_files(repo_id)
                    if p.lower().endswith((".jsonl", ".json", ".parquet", ".csv"))
                    and "readme" not in p.lower()
                ]
            else:
                files = [
                    p
                    for p in hf_list_files(host, repo_id)
                    if p.lower().endswith((".jsonl", ".json", ".parquet", ".csv"))
                    and "readme" not in p.lower()
                ]
            if not files:
                errors.append(f"{provider}:{repo_id} (no files)")
                continue

            # If split I & II exist, load both; else load first
            split_files = sorted([f for f in files if re.search(r"aime2025[-_](i|ii|1|2)\.", f.lower())])
            to_load = split_files if len(split_files) >= 2 else [sorted(files)[0]]
            raw_rows: List[Dict[str, Any]] = []
            urls: List[str] = []
            for f in to_load:
                url = (
                    ms_download_url(repo_id, f)
                    if provider == "modelscope"
                    else hf_download_url(host, repo_id, f)
                )
                urls.append(url)
                raw = http_get_bytes(url, timeout=TIMEOUT)
                part_rows = _parse_by_ext(raw, f)
                part_label = "II" if re.search(r"(-ii|_ii|-2|_2)\.", f.lower()) else ("I" if len(to_load) == 2 else "")
                for pr in part_rows:
                    if part_label and "_part" not in pr:
                        pr["_part"] = part_label
                    raw_rows.append(pr)

            items: List[Dict[str, Any]] = []
            for idx, r in enumerate(raw_rows):
                prob = r.get("question") or r.get("problem") or r.get("Problem") or ""
                ans = r.get("answer") if r.get("answer") is not None else r.get("Answer")
                if not str(prob).strip() or ans is None:
                    continue
                part = r.get("_part") or ("I" if idx < 15 else "II")
                items.append(
                    {
                        "id": f"aime2025_{idx + 1:02d}",
                        "source_id": str(r.get("id") or r.get("ID") or f"2025-{part}-{(idx % 15) + 1}"),
                        "dataset": "aime_24_25",
                        "subset": f"aime2025_{part}",
                        "year": 2025,
                        "problem": str(prob).strip(),
                        "answer": normalize_int_answer(ans),
                        "solution": str(r.get("solution") or r.get("Solution") or "").strip(),
                    }
                )
            if len(items) == 30:
                return items, f"{repo_id} ({', '.join(urls)})"
            errors.append(f"{provider}:{repo_id} got {len(items)} rows")
        except Exception as exc:
            errors.append(f"{provider}:{host}:{repo_id} -> {type(exc).__name__}: {exc}")
            log(f"  aime25 candidate failed: {errors[-1]}")
    raise RuntimeError("All AIME 2025 candidates failed:\n  - " + "\n  - ".join(errors))


# ---------------------------------------------------------------------------
# 2. GPQA Diamond (60 items, stratified by High-level Domain)
# ---------------------------------------------------------------------------
def build_gpqa(out_dir: Path) -> Dict[str, Any]:
    log("=== Building GPQA Diamond (60 items stratified) ===")
    candidates = [
        ("hf", "https://hf-mirror.com", "di-zhang-fdu/gpqa_diamond_multi_choice", ["GPQA_DIAMOND_MC.json"]),
        ("hf", "https://huggingface.co", "di-zhang-fdu/gpqa_diamond_multi_choice", ["GPQA_DIAMOND_MC.json"]),
        ("hf", "https://hf-mirror.com", "hendrydong/gpqa_diamond", None),
        ("hf", "https://huggingface.co", "hendrydong/gpqa_diamond", None),
    ]

    raw_rows, src = _fetch_gpqa_rows(candidates)
    log(f"  loaded {len(raw_rows)} GPQA rows from {src}")

    rng = random.Random(SEED)
    normalized: List[Dict[str, Any]] = []
    for idx, r in enumerate(raw_rows):
        parsed = _normalize_gpqa_row(r, idx)
        if parsed is not None:
            normalized.append(parsed)

    if len(normalized) < 60:
        raise RuntimeError(f"Expected >=60 valid GPQA Diamond rows, got {len(normalized)} from {src}")

    # Deterministic stratified sampling by High-level Domain (60 items total)
    by_domain: Dict[str, List[Dict[str, Any]]] = {}
    for item in normalized:
        by_domain.setdefault(item["domain"], []).append(item)

    total = len(normalized)
    target = 60
    alloc: Dict[str, int] = {}
    remainders: List[Tuple[float, str]] = []
    used = 0
    for dom in sorted(by_domain.keys()):
        exact = len(by_domain[dom]) * target / total
        base = int(exact)
        alloc[dom] = base
        used += base
        remainders.append((exact - base, dom))
    remainders.sort(reverse=True)
    for _, dom in remainders[: target - used]:
        alloc[dom] += 1

    selected: List[Dict[str, Any]] = []
    for dom in sorted(by_domain.keys()):
        pool = list(by_domain[dom])
        rng.shuffle(pool)
        selected.extend(pool[: alloc[dom]])

    # Deterministic shuffle of choices for each selected item
    final_items: List[Dict[str, Any]] = []
    letters = ["A", "B", "C", "D"]
    for i, item in enumerate(selected, start=1):
        choice_pairs = list(item["_choice_pairs"])  # (text, is_correct)
        rng.shuffle(choice_pairs)
        choices = {letters[j]: choice_pairs[j][0] for j in range(4)}
        correct_letter = next(letters[j] for j in range(4) if choice_pairs[j][1])
        final_items.append(
            {
                "id": f"gpqa_d_{i:02d}",
                "source_id": item["source_id"],
                "dataset": "gpqa_diamond_60",
                "domain": item["domain"],
                "subdomain": item["subdomain"],
                "question": item["question"],
                "choices": choices,
                "answer": correct_letter,
            }
        )

    out_path = out_dir / "gpqa_diamond_60.jsonl"
    write_jsonl(out_path, final_items)
    log(f"Wrote {len(final_items)} items -> {out_path}")
    return {
        "file": out_path.name,
        "count": len(final_items),
        "source": src,
        "source_pool_size": len(normalized),
        "domain_distribution": dict(Counter(x["domain"] for x in final_items)),
        "answer_distribution": dict(sorted(Counter(x["answer"] for x in final_items).items())),
        "size_bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
    }


def _fetch_gpqa_rows(candidates) -> Tuple[List[Dict[str, Any]], str]:
    errors: List[str] = []
    for provider, host, repo_id, explicit_files in candidates:
        try:
            if explicit_files:
                pick = list(explicit_files)
            else:
                files = ms_list_files(repo_id) if provider == "modelscope" else hf_list_files(host, repo_id)
                data_files = [
                    p
                    for p in files
                    if p.lower().endswith((".json", ".jsonl", ".csv", ".parquet"))
                    and "readme" not in p.lower()
                    and "dataset_infos" not in p.lower()
                ]
                diamond_files = [p for p in data_files if "diamond" in p.lower()]
                pick = diamond_files if diamond_files else (data_files if "diamond" in repo_id.lower() else [])
            if not pick:
                errors.append(f"{provider}:{repo_id} (no diamond file)")
                continue
            pick.sort(
                key=lambda p: (
                    0 if p.lower().endswith(".json") else (1 if p.lower().endswith(".jsonl") else (2 if p.lower().endswith(".csv") else 3)),
                    p,
                )
            )
            chosen = pick[0]
            url = (
                ms_download_url(repo_id, chosen)
                if provider == "modelscope"
                else hf_download_url(host, repo_id, chosen)
            )
            raw = http_get_bytes(url, timeout=TIMEOUT)
            rows = _parse_by_ext(raw, chosen)
            if len(rows) >= 60:
                return rows, f"{repo_id}/{chosen} ({url})"
            errors.append(f"{url} only {len(rows)} rows")
        except Exception as exc:
            errors.append(f"{provider}:{host}:{repo_id} -> {type(exc).__name__}: {exc}")
            log(f"  gpqa candidate failed: {errors[-1]}")
    raise RuntimeError("All GPQA Diamond candidates failed:\n  - " + "\n  - ".join(errors))


def _infer_gpqa_domain(text: str) -> str:
    tl = text.lower()
    chem_kw = (
        "reaction", "compound", "molecule", "organic", "reagent", "synthesis", "nmr",
        "acid", "alkene", "carbonyl", "solvent", "ester", "ketone", "benzene", "bromide",
        "chloride", "dmso", "pyridine", "methyl", "isomer", "enthalpy", "ph ", "catalyst",
        "ligand", "oxidation", "reduction", "enantiomer", "diastereomer", "stereochem",
        "product 1", "product 2", "product 3", "h2o", "nacl", "molar", "titration",
    )
    bio_kw = (
        "gene", "protein", "dna", "rna", "mutation", "cell", "mrna", "enzyme", "plasmid",
        "chromosome", "allele", "pcr", "crispr", "transcription", "translation", "ribosom",
        "antibody", "receptor", "pathway", "neuron", "mitochondri", "bacteria", "virus",
        "phenotype", "genotype", "exon", "intron", "promoter", "amino acid", "peptide",
    )
    phys_kw = (
        "quantum", "photon", "electron", "wavefunction", "hamiltonian", "relativistic",
        "lorentz", "velocity", "momentum", "magnetic", "electric field", "spacetime",
        "black hole", "star", "galaxy", "redshift", "wavelength", "frequency", "boson",
        "fermion", "spin", "eigenvalue", "schrodinger", "ev", "kelvin", "joule", "tesla",
        "angular", "orbit", "neutron", "proton", "quark", "decay", "cross section",
    )
    scores = {
        "Chemistry": sum(1 for k in chem_kw if k in tl),
        "Biology": sum(1 for k in bio_kw if k in tl),
        "Physics": sum(1 for k in phys_kw if k in tl),
    }
    best = max(scores.items(), key=lambda kv: kv[1])
    return best[0] if best[1] > 0 else "Physics"


def _parse_embedded_mc(raw_q: str, ans_letter: str) -> Optional[Tuple[str, List[Tuple[str, bool]]]]:
    text = raw_q.strip()
    # Strip standard GPQA MC wrapper instruction if present
    text = re.sub(
        r"^Answer the following multiple choice question\..*?Think step by step before answering\.\s*",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()
    # Locate the final A) ... B) ... C) ... D) ... option block
    m = re.search(
        r"\n+\s*A\)\s*(.*?)\n+\s*B\)\s*(.*?)\n+\s*C\)\s*(.*?)\n+\s*D\)\s*(.*?)\s*$",
        text,
        flags=re.DOTALL,
    )
    if not m:
        return None
    stem = text[: m.start()].strip()
    opts = [m.group(i).strip() for i in range(1, 5)]
    if not stem or any(not o for o in opts):
        return None
    ans = ans_letter.strip().upper()
    if ans not in ("A", "B", "C", "D"):
        return None
    ci = "ABCD".index(ans)
    return stem, [(opts[j], j == ci) for j in range(4)]


def _normalize_gpqa_row(r: Dict[str, Any], idx: int) -> Optional[Dict[str, Any]]:
    question = r.get("Question") or r.get("question") or r.get("problem") or ""
    if not str(question).strip():
        return None
    raw_domain = str(r.get("High-level domain") or r.get("High-level Domain") or r.get("domain") or "").strip()
    subdomain = str(r.get("Subdomain") or r.get("subdomain") or "").strip()

    # Format A: Correct Answer + Incorrect Answer 1..3
    if r.get("Correct Answer") is not None and r.get("Incorrect Answer 1") is not None:
        pairs = [
            (str(r["Correct Answer"]).strip(), True),
            (str(r["Incorrect Answer 1"]).strip(), False),
            (str(r["Incorrect Answer 2"]).strip(), False),
            (str(r["Incorrect Answer 3"]).strip(), False),
        ]
        stem = str(question).strip()
    # Format B: choices list + answer letter/index
    elif isinstance(r.get("choices"), list) and len(r["choices"]) == 4:
        ans = str(r.get("answer") or r.get("target") or "").strip().upper()
        if ans in ("A", "B", "C", "D"):
            ci = "ABCD".index(ans)
        elif ans.isdigit() and 0 <= int(ans) < 4:
            ci = int(ans)
        else:
            return None
        pairs = [(str(c).strip(), j == ci) for j, c in enumerate(r["choices"])]
        stem = str(question).strip()
    # Format C: options embedded inside question string (di-zhang-fdu/gpqa_diamond_multi_choice)
    elif r.get("answer") is not None:
        parsed = _parse_embedded_mc(str(question), str(r["answer"]))
        if parsed is None:
            return None
        stem, pairs = parsed
    else:
        return None

    if any(not txt for txt, _ in pairs):
        return None

    domain = raw_domain if raw_domain else _infer_gpqa_domain(stem + " " + " ".join(p[0] for p in pairs))
    return {
        "source_id": str(r.get("Record ID") or r.get("id") or f"gpqa_{idx + 1}"),
        "domain": domain,
        "subdomain": subdomain,
        "question": stem,
        "_choice_pairs": pairs,
    }


# ---------------------------------------------------------------------------
# 3. LiveCodeBench (60 items: 30 Medium + 30 Hard from recent releases)
# ---------------------------------------------------------------------------
def _decode_lcb_tests(raw_field: Any, is_private: bool = False) -> List[Dict[str, Any]]:
    if raw_field is None:
        return []
    if isinstance(raw_field, list):
        tests = raw_field
    elif isinstance(raw_field, str):
        s = raw_field.strip()
        if not s:
            return []
        try:
            tests = json.loads(s)
        except json.JSONDecodeError:
            if is_private:
                try:
                    decoded = pickle.loads(zlib.decompress(base64.b64decode(s.encode("utf-8"))))
                    if isinstance(decoded, str):
                        tests = json.loads(decoded)
                    elif isinstance(decoded, list):
                        tests = decoded
                    else:
                        return []
                except Exception as exc:
                    log(f"    failed decoding private tests: {exc}")
                    return []
            else:
                return []
    else:
        return []

    cleaned: List[Dict[str, Any]] = []
    for t in tests:
        if not isinstance(t, dict):
            continue
        inp = str(t.get("input", ""))
        out = str(t.get("output", ""))
        if len(inp) > MAX_SINGLE_TEST_CHARS or len(out) > MAX_SINGLE_TEST_CHARS:
            continue
        cleaned.append(
            {
                "input": inp,
                "output": out,
                "testtype": str(t.get("testtype") or "stdin"),
            }
        )
    return cleaned


def _sample_tests(tests: List[Dict[str, Any]], cap: int) -> List[Dict[str, Any]]:
    if len(tests) <= cap:
        return tests
    # Keep first, last, and evenly spaced representatives across the suite
    step = (len(tests) - 1) / (cap - 1)
    idxs = sorted({round(i * step) for i in range(cap)})
    return [tests[i] for i in idxs]


def build_livecodebench(out_dir: Path) -> Dict[str, Any]:
    log("=== Building LiveCodeBench (60 items: 30 Medium + 30 Hard) ===")
    candidates = [
        ("hf", "https://hf-mirror.com", "livecodebench/code_generation_lite"),
        ("hf", "https://huggingface.co", "livecodebench/code_generation_lite"),
    ]
    raw_rows, src = _fetch_lcb_recent_files(candidates)
    log(f"  loaded {len(raw_rows)} raw LiveCodeBench rows from {src}")

    # Deduplicate by question_id
    by_qid: Dict[str, Dict[str, Any]] = {}
    for r in raw_rows:
        qid = str(r.get("question_id") or r.get("id") or "")
        if not qid:
            continue
        by_qid[qid] = r

    medium_pool: List[Dict[str, Any]] = []
    hard_pool: List[Dict[str, Any]] = []
    for qid, r in by_qid.items():
        diff = str(r.get("difficulty") or "").strip().lower()
        if diff not in ("medium", "hard"):
            continue
        content = str(r.get("question_content") or "").strip()
        if not content:
            continue
        pub_tests = _decode_lcb_tests(r.get("public_test_cases"), is_private=False)
        priv_tests = _decode_lcb_tests(r.get("private_test_cases"), is_private=True)
        # Prefer having ≥3 total tests (or ≥3 private tests if available)
        all_tests = pub_tests + priv_tests
        if len(all_tests) < 3:
            continue

        # Cap oversized private test suites at 20 representative cases
        priv_capped = _sample_tests(priv_tests, MAX_PRIVATE_TESTS) if priv_tests else []
        pub_capped = _sample_tests(pub_tests, 10) if pub_tests else []
        meta_raw = r.get("metadata")
        meta = {}
        if isinstance(meta_raw, dict):
            meta = meta_raw
        elif isinstance(meta_raw, str) and meta_raw.strip():
            try:
                meta = json.loads(meta_raw)
            except json.JSONDecodeError:
                meta = {}
        fn_name = str(meta.get("func_name") or "").strip()
        sample_test_type = (pub_capped or priv_capped)[0].get("testtype", "stdin")
        test_type = "functional" if (fn_name or sample_test_type == "functional") else "stdin"

        item = {
            "id": f"lcb_{qid}",
            "question_id": qid,
            "dataset": "livecodebench_60",
            "title": str(r.get("question_title") or "").strip(),
            "platform": str(r.get("platform") or "").strip(),
            "difficulty": diff,
            "contest_date": str(r.get("contest_date") or "").strip(),
            "question_content": content,
            "starter_code": str(r.get("starter_code") or "").strip(),
            "test_type": test_type,
            "fn_name": fn_name,
            "public_test_cases": pub_capped,
            "private_test_cases": priv_capped,
            "original_private_test_count": len(priv_tests),
        }
        if diff == "medium":
            medium_pool.append(item)
        else:
            hard_pool.append(item)

    log(f"  eligible pools: medium={len(medium_pool)}, hard={len(hard_pool)}")
    if len(medium_pool) < 30 or len(hard_pool) < 30:
        raise RuntimeError(
            f"Not enough LiveCodeBench Medium/Hard items: medium={len(medium_pool)}, hard={len(hard_pool)}"
        )

    # Sort by contest_date descending to focus on the most recent (lowest contamination) problems
    medium_pool.sort(key=lambda x: (x["contest_date"], x["id"]), reverse=True)
    hard_pool.sort(key=lambda x: (x["contest_date"], x["id"]), reverse=True)

    # Take most recent window (top 90 or full pool if smaller) and deterministically pick 30
    # Wait: taking strictly top 60 most recent gives freshest anti-contamination slice while balancing platforms
    rng = random.Random(SEED)
    med_recent = medium_pool[: min(len(medium_pool), 60)]
    hard_recent = hard_pool[: min(len(hard_pool), 60)]
    rng.shuffle(med_recent)
    rng.shuffle(hard_recent)

    selected = med_recent[:30] + hard_recent[:30]
    # Sort neatly by difficulty then contest_date desc
    selected.sort(key=lambda x: (0 if x["difficulty"] == "medium" else 1, x["contest_date"], x["id"]))

    out_path = out_dir / "livecodebench_60.jsonl"
    write_jsonl(out_path, selected)
    dates = sorted([x["contest_date"] for x in selected if x["contest_date"]])
    log(f"Wrote {len(selected)} items -> {out_path}")
    return {
        "file": out_path.name,
        "count": len(selected),
        "source": src,
        "difficulty_distribution": dict(Counter(x["difficulty"] for x in selected)),
        "platform_distribution": dict(Counter(x["platform"] for x in selected)),
        "test_type_distribution": dict(Counter(x["test_type"] for x in selected)),
        "contest_date_range": [dates[0], dates[-1]] if dates else [],
        "size_bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
    }


def _fetch_lcb_recent_files(candidates) -> Tuple[List[Dict[str, Any]], str]:
    errors: List[str] = []
    for provider, host, repo_id in candidates:
        try:
            files = ms_list_files(repo_id) if provider == "modelscope" else hf_list_files(host, repo_id)
            jsonl_files = sorted([p for p in files if p.lower().endswith(".jsonl") and "test" in p.lower()])
            if not jsonl_files:
                jsonl_files = sorted([p for p in files if p.lower().endswith(".jsonl")])
            if not jsonl_files:
                errors.append(f"{provider}:{repo_id} (no jsonl files)")
                continue

            # Grab the latest 2-3 monthly shards (e.g. test6.jsonl, test5.jsonl, test4.jsonl) to get >=30 med + >=30 hard recent items
            def _shard_num(p: str) -> Tuple[int, str]:
                m = re.search(r"(\d+)", Path(p).stem)
                return (int(m.group(1)) if m else -1, p)

            jsonl_files.sort(key=_shard_num, reverse=True)
            rows: List[Dict[str, Any]] = []
            used_urls: List[str] = []
            for f in jsonl_files[:3]:
                url = (
                    ms_download_url(repo_id, f)
                    if provider == "modelscope"
                    else hf_download_url(host, repo_id, f)
                )
                raw = http_get_bytes(url, timeout=STREAM_TIMEOUT)
                rows.extend(parse_jsonl_bytes(raw))
                used_urls.append(f"{f}")
                # Quick check if we already have plenty of medium and hard
                med = sum(1 for r in rows if str(r.get("difficulty", "")).lower() == "medium")
                hard = sum(1 for r in rows if str(r.get("difficulty", "")).lower() == "hard")
                if med >= 35 and hard >= 35:
                    break
            if rows:
                return rows, f"{repo_id} ({', '.join(used_urls)} via {host})"
            errors.append(f"{provider}:{repo_id} (0 rows)")
        except Exception as exc:
            errors.append(f"{provider}:{host}:{repo_id} -> {type(exc).__name__}: {exc}")
            log(f"  lcb candidate failed: {errors[-1]}")
    raise RuntimeError("All LiveCodeBench candidates failed:\n  - " + "\n  - ".join(errors))


# ---------------------------------------------------------------------------
# 4. LongBench-v2 (40 items: 10 per length bucket)
# ---------------------------------------------------------------------------
def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimator for mixed English/Chinese/code text."""
    if not text:
        return 0
    # Count CJK chars (~0.8 tokens/char) and non-CJK chars (~0.27 tokens/char)
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = len(text) - cjk
    return max(1, int(round(cjk * 0.8 + other / 3.7)))


def bucket_for_tokens(tokens: int) -> str:
    if tokens < 32_000:
        return "<32k"
    if tokens < 128_000:
        return "32k-128k"
    if tokens < 200_000:
        return "128k-200k"
    return ">200k"


def build_longbench_v2(out_dir: Path) -> Dict[str, Any]:
    log("=== Building LongBench-v2 (40 items: 10 per length bucket) ===")
    candidates = [
        ("hf", "https://hf-mirror.com", "THUDM/LongBench-v2", ["data.json"]),
        ("hf", "https://hf-mirror.com", "zai-org/LongBench-v2", ["data.json"]),
        ("hf", "https://huggingface.co", "THUDM/LongBench-v2", ["data.json"]),
        ("hf", "https://huggingface.co", "zai-org/LongBench-v2", ["data.json"]),
    ]
    raw_rows, src = fetch_first_working_table(
        candidates,
        lambda p: p.lower().endswith((".json", ".jsonl")) and "readme" not in p.lower(),
        stream_timeout=300,
    )
    log(f"  loaded {len(raw_rows)} LongBench-v2 rows from {src}")

    priority_domains = {
        "Code Repository Understanding": 0,
        "Long Structured Data Understanding": 1,
        "Multi-Document QA": 2,
    }

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "<32k": [],
        "32k-128k": [],
        "128k-200k": [],
        ">200k": [],
    }
    for idx, r in enumerate(raw_rows):
        context = str(r.get("context") or "")
        question = str(r.get("question") or "").strip()
        ans = str(r.get("answer") or "").strip().upper()
        if not context or not question or ans not in ("A", "B", "C", "D"):
            continue
        choices = {
            "A": str(r.get("choice_A") or "").strip(),
            "B": str(r.get("choice_B") or "").strip(),
            "C": str(r.get("choice_C") or "").strip(),
            "D": str(r.get("choice_D") or "").strip(),
        }
        if any(not v for v in choices.values()):
            continue
        est_tok = estimate_tokens(context + "\n" + question)
        bkt = bucket_for_tokens(est_tok)
        domain = str(r.get("domain") or "Unknown").strip()
        sub_domain = str(r.get("sub_domain") or "").strip()
        difficulty = str(r.get("difficulty") or "").strip().lower()
        orig_len = str(r.get("length") or "").strip().lower()
        item = {
            "id": f"lbv2_{r.get('_id') or idx}",
            "source_id": str(r.get("_id") or idx),
            "dataset": "longbench_v2_40",
            "domain": domain,
            "sub_domain": sub_domain,
            "difficulty": difficulty,
            "orig_length_tag": orig_len,
            "est_tokens": est_tok,
            "length_bucket": bkt,
            "context": context,
            "question": question,
            "choices": choices,
            "answer": ans,
        }
        buckets[bkt].append(item)

    log("  available counts per bucket: " + ", ".join(f"{k}={len(v)}" for k, v in buckets.items()))
    for k, v in buckets.items():
        if len(v) < 10:
            raise RuntimeError(f"LongBench-v2 bucket {k} has only {len(v)} items (<10 required)!")

    rng = random.Random(SEED)
    selected: List[Dict[str, Any]] = []
    for bkt in ("<32k", "32k-128k", "128k-200k", ">200k"):
        pool = list(buckets[bkt])
        rng.shuffle(pool)  # deterministic tie-breaking

        def _sort_key(x: Dict[str, Any]) -> Tuple[int, int, int, int]:
            # For >200k prefer 220k-500k to keep file size reasonable while clearly exceeding 200k
            if bkt == ">200k":
                in_sweet_spot = 0 if 220_000 <= x["est_tokens"] <= 500_000 else (1 if x["est_tokens"] <= 700_000 else 2)
            else:
                in_sweet_spot = 0
            dom_pri = priority_domains.get(x["domain"], 5)
            diff_pri = 0 if x["difficulty"] == "hard" else 1
            return (in_sweet_spot, dom_pri, diff_pri, x["est_tokens"] if bkt == ">200k" else 0)

        pool.sort(key=_sort_key)
        # Ensure domain diversity while respecting priority: pick max 4 per domain first, then fill
        chosen: List[Dict[str, Any]] = []
        dom_counts: Counter = Counter()
        for item in pool:
            if len(chosen) >= 10:
                break
            if dom_counts[item["domain"]] < 4:
                chosen.append(item)
                dom_counts[item["domain"]] += 1
        if len(chosen) < 10:
            chosen_ids = {c["id"] for c in chosen}
            for item in pool:
                if len(chosen) >= 10:
                    break
                if item["id"] not in chosen_ids:
                    chosen.append(item)
        chosen.sort(key=lambda x: x["est_tokens"])
        selected.extend(chosen)

    out_path = out_dir / "longbench_v2_40.jsonl"
    write_jsonl(out_path, selected)
    log(f"Wrote {len(selected)} items -> {out_path}")
    bkt_stats = {}
    for bkt in ("<32k", "32k-128k", "128k-200k", ">200k"):
        toks = [x["est_tokens"] for x in selected if x["length_bucket"] == bkt]
        bkt_stats[bkt] = {"count": len(toks), "min_est_tokens": min(toks), "max_est_tokens": max(toks)}
    return {
        "file": out_path.name,
        "count": len(selected),
        "source": src,
        "available_bucket_counts": {k: len(v) for k, v in buckets.items()},
        "bucket_stats": bkt_stats,
        "domain_distribution": dict(Counter(x["domain"] for x in selected)),
        "difficulty_distribution": dict(Counter(x["difficulty"] for x in selected)),
        "size_bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build stratified 220-item quantization benchmark suite.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for JSONL datasets")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["aime", "gpqa", "lcb", "longbench"],
        help="Optionally rebuild only selected datasets",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = set(args.only) if args.only else {"aime", "gpqa", "lcb", "longbench"}

    manifest_path = out_dir / "manifest.json"
    manifest: Dict[str, Any] = {
        "suite_name": "DeepSeek-V4.1 Quantization & Context Degradation Benchmark (Lite-220)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "datasets": {},
    }
    if manifest_path.exists() and args.only:
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(old.get("datasets"), dict):
                manifest["datasets"] = old["datasets"]
        except Exception:
            pass

    if "aime" in targets:
        manifest["datasets"]["aime_24_25"] = build_aime(out_dir)
    if "gpqa" in targets:
        manifest["datasets"]["gpqa_diamond_60"] = build_gpqa(out_dir)
    if "lcb" in targets:
        manifest["datasets"]["livecodebench_60"] = build_livecodebench(out_dir)
    if "longbench" in targets:
        manifest["datasets"]["longbench_v2_40"] = build_longbench_v2(out_dir)

    total_items = sum(d.get("count", 0) for d in manifest["datasets"].values())
    total_bytes = sum(d.get("size_bytes", 0) for d in manifest["datasets"].values())
    manifest["total_items"] = total_items
    manifest["total_size_bytes"] = total_bytes
    manifest["total_size_mb"] = round(total_bytes / (1024 * 1024), 2)

    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"Done! Total items={total_items}, total size={manifest['total_size_mb']} MB -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
