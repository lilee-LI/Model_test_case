#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
judge_code.py - Isolated subprocess Python executor for LiveCodeBench test cases.

Supports both:
  - stdin mode: feeds test input to stdin, compares normalized stdout lines.
  - functional mode: loads candidate code, calls Solution().<fn_name>(*args) or <fn_name>(*args)
    with JSON-parsed line-by-line arguments, and compares return value against JSON-parsed output.

Per-test timeout defaults to 5s with output truncation guards to avoid runaway loops or memory bombs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_TIMEOUT = 5.0
MAX_OUTPUT_CHARS = 200_000

FUNCTIONAL_HARNESS = r'''
import json
import math
import sys
from typing import Any

# Common competitive-programming imports pre-available (matches LeetCode/LCB environment)
import collections
import functools
import heapq
import itertools
import bisect
import re
import string
from collections import Counter, defaultdict, deque
from functools import cache, lru_cache, reduce
from heapq import heappop, heappush, heapify
from itertools import accumulate, combinations, permutations, product
from math import ceil, comb, floor, gcd, inf, isqrt, lcm, log2, sqrt
from typing import Dict, List, Optional, Set, Tuple, Union

def _safe_load(s: str):
    s = s.strip()
    if s == "":
        return None
    try:
        return json.loads(s)
    except Exception:
        # Fallback for Python literals (True/False/None/tuples)
        import ast
        return ast.literal_eval(s)

def _equal(a: Any, b: Any) -> bool:
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_equal(a[k], b[k]) for k in a)
    return a == b

def main():
    meta = json.loads(sys.stdin.read())
    code_path = meta["code_path"]
    fn_name = meta["fn_name"]
    raw_input = meta["input"]
    raw_output = meta["output"]

    with open(code_path, "r", encoding="utf-8") as f:
        user_code = f.read()

    ns: Dict[str, Any] = {
        "__name__": "__lcb_candidate__",
        "collections": collections,
        "functools": functools,
        "heapq": heapq,
        "itertools": itertools,
        "bisect": bisect,
        "math": math,
        "re": re,
        "string": string,
        "Counter": Counter,
        "defaultdict": defaultdict,
        "deque": deque,
        "cache": cache,
        "lru_cache": lru_cache,
        "reduce": reduce,
        "heappop": heappop,
        "heappush": heappush,
        "heapify": heapify,
        "accumulate": accumulate,
        "combinations": combinations,
        "permutations": permutations,
        "product": product,
        "ceil": ceil,
        "comb": comb,
        "floor": floor,
        "gcd": gcd,
        "inf": inf,
        "isqrt": isqrt,
        "lcm": lcm,
        "log2": log2,
        "sqrt": sqrt,
        "Dict": Dict,
        "List": List,
        "Optional": Optional,
        "Set": Set,
        "Tuple": Tuple,
        "Union": Union,
    }
    exec(compile(user_code, code_path, "exec"), ns)

    fn = None
    if "Solution" in ns and isinstance(ns["Solution"], type):
        inst = ns["Solution"]()
        if hasattr(inst, fn_name):
            fn = getattr(inst, fn_name)
    if fn is None and fn_name in ns and callable(ns[fn_name]):
        fn = ns[fn_name]
    if fn is None:
        print(json.dumps({"passed": False, "error": f"Function or Solution.{fn_name} not found"}))
        return

    lines = [ln for ln in raw_input.splitlines() if ln.strip() != ""]
    args = [_safe_load(ln) for ln in lines]
    expected = _safe_load(raw_output)

    actual = fn(*args)
    if isinstance(expected, tuple):
        expected = list(expected)
    if isinstance(actual, tuple):
        actual = list(actual)

    passed = _equal(actual, expected)
    out = {"passed": bool(passed)}
    if not passed:
        out["error"] = f"Mismatch: expected={repr(expected)[:200]}, actual={repr(actual)[:200]}"
    print(json.dumps(out))

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(json.dumps({"passed": False, "error": f"{type(e).__name__}: {e}"[:300]}))
'''


def _normalize_stdout(s: str) -> str:
    lines = [ln.rstrip() for ln in s.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def _compare_stdin_output(actual: str, expected: str) -> bool:
    norm_a = _normalize_stdout(actual)
    norm_e = _normalize_stdout(expected)
    if norm_a == norm_e:
        return True
    toks_a = norm_a.split()
    toks_e = norm_e.split()
    if len(toks_a) != len(toks_e):
        return False
    for ta, te in zip(toks_a, toks_e):
        if ta == te:
            continue
        try:
            fa, fe = float(ta), float(te)
            if abs(fa - fe) <= 1e-6 * max(1.0, abs(fe)):
                continue
        except ValueError:
            pass
        return False
    return True


def _run_stdin_case(
    code_path: str,
    inp: str,
    expected: str,
    timeout: float,
    python_exe: str,
) -> Tuple[bool, Optional[str]]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [python_exe, "-I", code_path],
            input=inp,
            text=True,
            capture_output=True,
            timeout=timeout,
            env=env,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return False, f"TimeoutExpired (>{timeout}s)"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"

    if proc.returncode != 0:
        err = (proc.stderr or "").strip().replace("\n", " | ")[:300]
        return False, f"RuntimeError (rc={proc.returncode}): {err}"

    stdout = proc.stdout[:MAX_OUTPUT_CHARS]
    if _compare_stdin_output(stdout, expected):
        return True, None
    return False, (
        f"WrongAnswer: expected={_normalize_stdout(expected)[:160]!r}, "
        f"actual={_normalize_stdout(stdout)[:160]!r}"
    )


def _run_functional_case(
    code_path: str,
    harness_path: str,
    fn_name: str,
    inp: str,
    expected: str,
    timeout: float,
    python_exe: str,
) -> Tuple[bool, Optional[str]]:
    payload = json.dumps(
        {
            "code_path": code_path,
            "fn_name": fn_name,
            "input": inp,
            "output": expected,
        }
    )
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [python_exe, "-I", harness_path],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout,
            env=env,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return False, f"TimeoutExpired (>{timeout}s)"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"

    if proc.returncode != 0:
        err = (proc.stderr or "").strip().replace("\n", " | ")[:300]
        return False, f"RuntimeError (rc={proc.returncode}): {err}"

    raw_out = (proc.stdout or "").strip().splitlines()
    if not raw_out:
        return False, f"EmptyHarnessOutput: stderr={(proc.stderr or '')[:200]}"
    try:
        res = json.loads(raw_out[-1])
        return bool(res.get("passed", False)), res.get("error")
    except json.JSONDecodeError:
        return False, f"InvalidHarnessJSON: {raw_out[-1][:200]}"


def judge_solution(
    code: str,
    test_cases: List[Dict[str, Any]],
    test_type: str = "stdin",
    fn_name: str = "",
    timeout: float = DEFAULT_TIMEOUT,
    stop_on_first_failure: bool = True,
    python_exe: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute candidate Python code against all provided test cases.
    Returns dict:
      {
        "passed": bool,
        "num_passed": int,
        "num_total": int,
        "error": Optional[str],
        "failed_index": Optional[int]
      }
    """
    if not code or not code.strip():
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": len(test_cases),
            "error": "EmptyCode",
            "failed_index": 0 if test_cases else None,
        }
    if not test_cases:
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": 0,
            "error": "NoTestCases",
            "failed_index": None,
        }

    try:
        compile(code, "<candidate>", "exec")
    except SyntaxError as exc:
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": len(test_cases),
            "error": f"SyntaxError: {exc.msg} (line {exc.lineno})",
            "failed_index": 0,
        }

    exe = python_exe or sys.executable
    use_functional = test_type == "functional" and bool(fn_name)

    with tempfile.TemporaryDirectory(prefix="lcb_judge_") as tmpdir:
        code_path = str(Path(tmpdir) / "solution.py")
        Path(code_path).write_text(code, encoding="utf-8")
        harness_path = ""
        if use_functional:
            harness_path = str(Path(tmpdir) / "harness.py")
            Path(harness_path).write_text(FUNCTIONAL_HARNESS, encoding="utf-8")

        num_passed = 0
        first_error: Optional[str] = None
        failed_idx: Optional[int] = None

        for idx, tc in enumerate(test_cases):
            inp = str(tc.get("input", ""))
            exp = str(tc.get("output", ""))
            if use_functional:
                ok, err = _run_functional_case(code_path, harness_path, fn_name, inp, exp, timeout, exe)
            else:
                ok, err = _run_stdin_case(code_path, inp, exp, timeout, exe)

            if ok:
                num_passed += 1
            else:
                if failed_idx is None:
                    failed_idx = idx
                    first_error = err
                if stop_on_first_failure:
                    break

        return {
            "passed": num_passed == len(test_cases),
            "num_passed": num_passed,
            "num_total": len(test_cases),
            "error": first_error,
            "failed_index": failed_idx,
        }


if __name__ == "__main__":
    sample_code = textwrap.dedent(
        """
        import sys
        data = sys.stdin.read().split()
        print(int(data[0]) + int(data[1]))
        """
    )
    print(judge_solution(sample_code, [{"input": "2 3\n", "output": "5\n"}], test_type="stdin"))
