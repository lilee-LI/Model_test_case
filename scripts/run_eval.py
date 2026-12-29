#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_eval.py - Dual-backend (internal `codeagent` CLI & OpenAI-compatible API)
concurrent evaluator for the DeepSeek-V4.1 Quantization & Context Degradation
Benchmark (Lite-220).

Features:
  - Backend `"cli"` (default when `command_template` is configured): invokes
    internal `codeagent` CLI directly with:
      * input_mode: "stdin" (default) | "file" ({prompt_file}) | "arg" ({prompt})
      * output_mode: "text" (default) | "json" | "jsonl_stream"
      * isolated_cwd: spawns in a fresh empty temp dir to prevent answer peeking
      * `--test-cli`: 5-second probe to verify your command_template before running 220 items
  - Backend `"openai"`: lazy-imports `openai` SDK only when used (CLI mode needs zero third-party deps).
  - Thread-safe append-only JSONL checkpointing & automatic resume.
  - Dual thinking extraction (`reasoning_content` field AND `<think>...</think>` tags).
  - Quantization pathology telemetry: finish_reason, is_truncated, is_repetition_collapse,
    error_type (context_length_exceeded recorded cleanly as score=0), token usage / overhead.
  - Exact automated graders for AIME 24/25, GPQA Diamond, LiveCodeBench, LongBench-v2.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from judge_code import judge_solution  # noqa: E402

DATASET_FILES = {
    "aime_24_25": "aime_24_25.jsonl",
    "gpqa_diamond_60": "gpqa_diamond_60.jsonl",
    "livecodebench_60": "livecodebench_60.jsonl",
    "longbench_v2_40": "longbench_v2_40.jsonl",
}

_WRITE_LOCK = threading.Lock()
_PRINT_LOCK = threading.Lock()


def safe_print(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return rows


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _WRITE_LOCK:
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = len(text) - cjk
    return max(1, int(round(cjk * 0.8 + other / 3.7)))


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------
def build_messages(dataset_name: str, item: Dict[str, Any]) -> List[Dict[str, str]]:
    if dataset_name == "aime_24_25":
        prompt = (
            "Solve the following mathematics competition problem step by step.\n"
            "Put your final integer answer inside \\boxed{}.\n\n"
            f"{item['problem']}"
        )
        return [{"role": "user", "content": prompt}]

    if dataset_name == "gpqa_diamond_60":
        ch = item["choices"]
        prompt = (
            "Answer the following graduate-level multiple-choice science question. "
            "Reason carefully step by step, then conclude with your final answer on a new line "
            "in the exact format: `Final Answer: \\boxed{X}` (where X is A, B, C, or D).\n\n"
            f"Question:\n{item['question']}\n\n"
            f"A) {ch['A']}\n"
            f"B) {ch['B']}\n"
            f"C) {ch['C']}\n"
            f"D) {ch['D']}\n"
        )
        return [{"role": "user", "content": prompt}]

    if dataset_name == "livecodebench_60":
        starter = item.get("starter_code", "").strip()
        if item.get("test_type") == "functional" and item.get("fn_name"):
            fmt_hint = (
                f"Implement the required solution in Python 3 using the exact class/function signature "
                f"(entry point: `{item['fn_name']}`). Output a single final ```python ... ``` code block."
            )
            if starter:
                fmt_hint += f"\n\nStarter code:\n```python\n{starter}\n```"
        else:
            fmt_hint = (
                "Write a complete, self-contained Python 3 program that reads from standard input (stdin) "
                "and writes the answer to standard output (stdout). "
                "Output a single final ```python ... ``` code block."
            )
        prompt = (
            "Solve the following competitive programming problem.\n"
            f"{fmt_hint}\n\n"
            f"Problem:\n{item['question_content']}\n"
        )
        return [{"role": "user", "content": prompt}]

    if dataset_name == "longbench_v2_40":
        ch = item["choices"]
        prompt = (
            "Read the provided context carefully and answer the multiple-choice question below.\n"
            "Analyze the relevant evidence thoroughly, then output your final answer on a new line "
            "in the exact format: `Final Answer: \\boxed{X}` (where X is A, B, C, or D).\n\n"
            f"=== CONTEXT START ===\n{item['context']}\n=== CONTEXT END ===\n\n"
            f"Question:\n{item['question']}\n\n"
            f"A) {ch['A']}\n"
            f"B) {ch['B']}\n"
            f"C) {ch['C']}\n"
            f"D) {ch['D']}\n\n"
            "Provide your reasoning and conclude with `Final Answer: \\boxed{X}`."
        )
        return [{"role": "user", "content": prompt}]

    raise ValueError(f"Unsupported dataset: {dataset_name}")


def flatten_messages(messages: List[Dict[str, str]]) -> str:
    if len(messages) == 1 and messages[0].get("role") == "user":
        return messages[0].get("content", "")
    parts: List[str] = []
    for m in messages:
        role = m.get("role", "user").upper()
        content = m.get("content", "")
        if role == "USER":
            parts.append(content)
        else:
            parts.append(f"[{role}]\n{content}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Thinking extraction & quantization pathology detection
# ---------------------------------------------------------------------------
def split_thinking(raw_content: str, reasoning_field: str = "") -> Tuple[str, str, bool]:
    """
    Returns (final_answer_text, thinking_text, has_unclosed_think).
    Handles both separate `reasoning_content` fields and inline `<think>...</think>` tags.
    """
    content = raw_content or ""
    reasoning_parts: List[str] = []
    if reasoning_field:
        reasoning_parts.append(reasoning_field)

    unclosed = False
    cleaned = content
    while "<think>" in cleaned:
        start = cleaned.find("<think>")
        end = cleaned.find("</think>", start + 7)
        if end == -1:
            unclosed = True
            reasoning_parts.append(cleaned[start + 7 :])
            cleaned = cleaned[:start]
            break
        reasoning_parts.append(cleaned[start + 7 : end])
        cleaned = cleaned[:start] + cleaned[end + 8 :]

    if "</think>" in cleaned:
        parts = cleaned.split("</think>", 1)
        reasoning_parts.append(parts[0])
        cleaned = parts[1]

    return cleaned.strip(), "\n".join(p for p in reasoning_parts if p).strip(), unclosed


def detect_repetition_collapse(text: str) -> Tuple[bool, str]:
    """Detects n-gram / line repetition loops typical of quantized reasoning models."""
    if not text or len(text) < 200:
        return False, ""

    tail = text[-6000:]
    counts: Dict[str, int] = {}
    for ln in tail.splitlines():
        s = ln.strip()
        if len(s) >= 25:
            counts[s] = counts.get(s, 0) + 1
            if counts[s] >= 5:
                return True, f"repeated_line(x{counts[s]}): {s[:60]!r}"

    m = re.search(r"(.{30,120}?)\1{3,}", tail, flags=re.DOTALL)
    if m:
        snippet = m.group(1).replace("\n", "\\n")[:60]
        return True, f"consecutive_loop: {snippet!r}"

    words = tail.split()
    if len(words) >= 160:
        n = 12
        ngrams: Dict[Tuple[str, ...], int] = {}
        for i in range(len(words) - n + 1):
            ng = tuple(words[i : i + n])
            c = ngrams.get(ng, 0) + 1
            ngrams[ng] = c
            if c >= 5:
                return True, f"repeated_12gram(x{c}): {' '.join(ng)[:60]!r}"

    return False, ""


# ---------------------------------------------------------------------------
# Answer extractors & graders
# ---------------------------------------------------------------------------
def _extract_last_boxed(text: str) -> Optional[str]:
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    i = idx + len(marker)
    depth = 1
    chars: List[str] = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        chars.append(c)
        i += 1
    if depth != 0:
        return None
    return "".join(chars).strip()


def extract_aime_answer(final_text: str) -> Optional[str]:
    boxed = _extract_last_boxed(final_text)
    if boxed is not None:
        m = re.search(r"-?\d+", boxed.replace(",", ""))
        if m:
            return str(int(m.group(0)))
    for pat in (
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\$?\s*(-?\d+)\s*\$?",
        r"\\mathbf\{(-?\d+)\}",
    ):
        matches = re.findall(pat, final_text, flags=re.IGNORECASE)
        if matches:
            return str(int(matches[-1]))
    tail = final_text[-200:]
    nums = re.findall(r"(?<!\d)(\d{1,3})(?!\d)", tail)
    if nums:
        return str(int(nums[-1]))
    return None


def extract_choice_answer(final_text: str) -> Optional[str]:
    boxed = _extract_last_boxed(final_text)
    if boxed is not None:
        m = re.search(r"\b([A-D])\b", boxed.upper())
        if m:
            return m.group(1)
        m2 = re.match(r"^\s*([A-D])[\.\)\s:]?", boxed.upper())
        if m2:
            return m2.group(1)

    patterns = [
        r"(?:final\s+answer|correct\s+answer|answer)\s*(?:is|:|=)\s*\**\s*\(?([A-D])\)?(?:\s|\.|,|\)|\*|$)",
        r"(?:therefore|thus|hence|so),?\s*(?:the\s+answer\s+is\s+)?\**\s*([A-D])\s*\**\.?\s*$",
        r"^\s*\**([A-D])\**\s*[\.\)]?\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, final_text, flags=re.IGNORECASE | re.MULTILINE)
        if matches:
            return matches[-1].upper()
    return None


def extract_python_code(final_text: str) -> Optional[str]:
    blocks = re.findall(r"```(?:python|py|python3)?\s*\n(.*?)```", final_text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        for blk in reversed(blocks):
            if blk.strip():
                return blk.strip()
    return None


def grade_response(
    dataset_name: str,
    item: Dict[str, Any],
    final_text: str,
    code_timeout: float = 5.0,
) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    if dataset_name == "aime_24_25":
        pred = extract_aime_answer(final_text)
        gold = str(item["answer"]).strip()
        return (pred is not None and pred == gold), pred, {"gold": gold}

    if dataset_name in ("gpqa_diamond_60", "longbench_v2_40"):
        pred = extract_choice_answer(final_text)
        gold = str(item["answer"]).strip().upper()
        return (pred == gold), pred, {"gold": gold}

    if dataset_name == "livecodebench_60":
        code = extract_python_code(final_text)
        if not code:
            return False, None, {"judge_error": "NoCodeBlockFound"}
        tests = list(item.get("public_test_cases", [])) + list(item.get("private_test_cases", []))
        res = judge_solution(
            code=code,
            test_cases=tests,
            test_type=item.get("test_type", "stdin"),
            fn_name=item.get("fn_name", ""),
            timeout=code_timeout,
            stop_on_first_failure=True,
        )
        return (
            bool(res["passed"]),
            code[:500],
            {
                "num_passed": res["num_passed"],
                "num_total": res["num_total"],
                "judge_error": res["error"],
                "failed_index": res["failed_index"],
            },
        )

    raise ValueError(f"Unknown dataset: {dataset_name}")


# ---------------------------------------------------------------------------
# Error classification & CLI / OpenAI / Mock backends
# ---------------------------------------------------------------------------
def _classify_error_text(text: str, fallback: str = "CLIError") -> str:
    msg = (text or "").lower()
    if any(
        k in msg
        for k in (
            "context length",
            "context_length_exceeded",
            "maximum context",
            "token limit",
            "too many tokens",
            "exceeds the maximum",
            "exceeds maximum",
            "input length",
            "prompt is too long",
            "max context",
            "200000",
            "200k",
            "context window",
        )
    ):
        return "context_length_exceeded"
    if "timeout" in msg or "timed out" in msg:
        return "timeout"
    if "rate limit" in msg or "429" in msg:
        return "rate_limit"
    return fallback


def _get_nested(obj: Any, dotted: str) -> Any:
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _parse_cli_json_obj(data: Dict[str, Any], model_cfg: Dict[str, Any]) -> Tuple[str, str, str, int, int, int]:
    """Extracts (content, reasoning, finish_reason, prompt_tok, comp_tok, reason_tok) from a JSON dict."""
    content = ""
    custom_field = str(model_cfg.get("json_content_field") or "").strip()
    if custom_field:
        v = _get_nested(data, custom_field)
        if v is not None:
            content = str(v)

    if not content:
        for path in ("result", "content", "response", "output", "text", "message.content", "choices.0.message.content"):
            v = _get_nested(data, path)
            if isinstance(v, str) and v:
                content = v
                break

    reasoning = ""
    for path in ("reasoning_content", "reasoning", "thinking", "message.reasoning_content", "choices.0.message.reasoning_content"):
        v = _get_nested(data, path)
        if isinstance(v, str) and v:
            reasoning = v
            break

    finish_reason = ""
    for path in ("finish_reason", "stop_reason", "choices.0.finish_reason"):
        v = _get_nested(data, path)
        if isinstance(v, str) and v:
            finish_reason = v
            break

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    prompt_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    comp_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    reason_tok = int(usage.get("reasoning_tokens") or 0)
    if not reason_tok and isinstance(usage.get("completion_tokens_details"), dict):
        reason_tok = int(usage["completion_tokens_details"].get("reasoning_tokens") or 0)
    return content, reasoning, finish_reason, prompt_tok, comp_tok, reason_tok


def _parse_cli_output(stdout: str, output_mode: str, model_cfg: Dict[str, Any]) -> Dict[str, Any]:
    raw_out = stdout or ""
    if output_mode == "json":
        text = raw_out.strip()
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                content, reasoning, finish_reason, p_tok, c_tok, r_tok = _parse_cli_json_obj(data, model_cfg)
                return {
                    "raw_content": content,
                    "reasoning_field": reasoning,
                    "finish_reason": finish_reason or "stop",
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "reasoning_tokens": r_tok,
                }
        except json.JSONDecodeError:
            # Try parsing the last JSON-like line if CLI printed logs before JSON
            for ln in reversed(text.splitlines()):
                ls = ln.strip()
                if ls.startswith("{") and ls.endswith("}"):
                    try:
                        data = json.loads(ls)
                        if isinstance(data, dict):
                            content, reasoning, finish_reason, p_tok, c_tok, r_tok = _parse_cli_json_obj(data, model_cfg)
                            return {
                                "raw_content": content,
                                "reasoning_field": reasoning,
                                "finish_reason": finish_reason or "stop",
                                "prompt_tokens": p_tok,
                                "completion_tokens": c_tok,
                                "reasoning_tokens": r_tok,
                            }
                    except json.JSONDecodeError:
                        continue
        # Graceful fallback to plain text
        return {
            "raw_content": raw_out,
            "reasoning_field": "",
            "finish_reason": "stop",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
        }

    if output_mode == "jsonl_stream":
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        finish_reason = ""
        p_tok = c_tok = r_tok = 0
        parsed_any = False
        for ln in raw_out.splitlines():
            ls = ln.strip()
            if not (ls.startswith("{") and ls.endswith("}")):
                continue
            try:
                ev = json.loads(ls)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            parsed_any = True
            c, r, fr, pt, ct, rt = _parse_cli_json_obj(ev, model_cfg)
            if c:
                content_parts.append(c)
            if r:
                reasoning_parts.append(r)
            if fr:
                finish_reason = fr
            if pt:
                p_tok = max(p_tok, pt)
            if ct:
                c_tok = max(c_tok, ct)
            if rt:
                r_tok = max(r_tok, rt)
        if parsed_any:
            return {
                "raw_content": "".join(content_parts),
                "reasoning_field": "".join(reasoning_parts),
                "finish_reason": finish_reason or "stop",
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "reasoning_tokens": r_tok,
            }

    return {
        "raw_content": raw_out,
        "reasoning_field": "",
        "finish_reason": "stop",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
    }


def _render_command(
    template: Any,
    mapping: Dict[str, str],
    use_shell: bool,
) -> Any:
    if isinstance(template, list):
        rendered = [str(part).format(**mapping) for part in template]
        return rendered
    if isinstance(template, str):
        rendered_str = template.format(**mapping)
        return rendered_str if use_shell else rendered_str.split()
    raise ValueError(f"command_template must be list or str, got {type(template).__name__}")


def get_backend(model_cfg: Dict[str, Any]) -> str:
    explicit = str(model_cfg.get("backend") or "").strip().lower()
    if explicit:
        return explicit
    if model_cfg.get("command_template"):
        return "cli"
    return "openai"


def call_cli_model(
    model_cfg: Dict[str, Any],
    messages: List[Dict[str, str]],
    sampling: Dict[str, Any],
    max_retries: int = 2,
) -> Dict[str, Any]:
    template = model_cfg.get("command_template")
    if not template:
        raise ValueError(f"CLI backend requires 'command_template' in model config: {model_cfg}")

    input_mode = str(model_cfg.get("input_mode") or "stdin").strip().lower()
    output_mode = str(model_cfg.get("output_mode") or "text").strip().lower()
    isolated_cwd = bool(model_cfg.get("isolated_cwd", True))
    use_shell = bool(model_cfg.get("shell", isinstance(template, str)))
    timeout_sec = float(model_cfg.get("timeout_sec", 600))

    prompt_text = flatten_messages(messages)
    prompt_bytes_len = len(prompt_text.encode("utf-8"))
    if input_mode == "arg" and prompt_bytes_len > 24_000:
        safe_print(
            f"[WARN] Prompt is {prompt_bytes_len} bytes with input_mode='arg'; "
            "consider switching to input_mode='stdin' or 'file' for LongBench-v2."
        )

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    if isinstance(model_cfg.get("env"), dict):
        for k, v in model_cfg["env"].items():
            env[str(k)] = str(v)

    last_err = ""
    last_err_type = "CLIError"
    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        tmp_ctx = tempfile.TemporaryDirectory(prefix="codeagent_iso_") if (isolated_cwd or input_mode == "file") else None
        try:
            cwd = tmp_ctx.name if (isolated_cwd and tmp_ctx is not None) else None
            prompt_file_path = ""
            stdin_data: Optional[str] = None
            if input_mode == "file":
                assert tmp_ctx is not None
                pf = Path(tmp_ctx.name) / "_prompt.txt"
                pf.write_text(prompt_text, encoding="utf-8")
                prompt_file_path = str(pf)
            elif input_mode == "stdin":
                stdin_data = prompt_text

            mapping = {
                "model": str(model_cfg.get("model", "")),
                "temperature": str(sampling.get("temperature", 0.6)),
                "top_p": str(sampling.get("top_p", 0.95)),
                "max_tokens": str(sampling.get("max_tokens", 32768)),
                "prompt_file": prompt_file_path,
                "prompt": prompt_text if input_mode == "arg" else "",
            }
            cmd = _render_command(template, mapping, use_shell=use_shell)

            proc = subprocess.run(
                cmd,
                input=stdin_data,
                text=True,
                capture_output=True,
                timeout=timeout_sec,
                cwd=cwd,
                env=env,
                shell=use_shell,
                encoding="utf-8",
                errors="replace",
            )
            latency = time.perf_counter() - t0
            if proc.returncode != 0:
                combined = f"{proc.stderr}\n{proc.stdout}".strip()
                err_type = _classify_error_text(combined, fallback=f"CLIExitCode_{proc.returncode}")
                last_err_type = err_type
                last_err = f"rc={proc.returncode}: {combined[:500]}"
                if err_type == "context_length_exceeded":
                    return {
                        "ok": False,
                        "raw_content": "",
                        "reasoning_field": "",
                        "finish_reason": "error",
                        "prompt_tokens": estimate_tokens(prompt_text),
                        "completion_tokens": 0,
                        "reasoning_tokens": 0,
                        "tokens_estimated": True,
                        "latency_sec": round(latency, 3),
                        "error_type": err_type,
                        "error_message": last_err,
                        "returncode": proc.returncode,
                    }
                if attempt < max_retries:
                    time.sleep(min(15.0, (2.0 ** attempt) + random.uniform(0, 1.0)))
                    continue
                return {
                    "ok": False,
                    "raw_content": "",
                    "reasoning_field": "",
                    "finish_reason": "error",
                    "prompt_tokens": estimate_tokens(prompt_text),
                    "completion_tokens": 0,
                    "reasoning_tokens": 0,
                    "tokens_estimated": True,
                    "latency_sec": round(latency, 3),
                    "error_type": err_type,
                    "error_message": last_err,
                    "returncode": proc.returncode,
                }

            parsed = _parse_cli_output(proc.stdout, output_mode=output_mode, model_cfg=model_cfg)
            est_flag = False
            if parsed["prompt_tokens"] == 0:
                parsed["prompt_tokens"] = estimate_tokens(prompt_text)
                est_flag = True
            if parsed["completion_tokens"] == 0 and (parsed["raw_content"] or parsed["reasoning_field"]):
                parsed["completion_tokens"] = estimate_tokens(parsed["raw_content"] + "\n" + parsed["reasoning_field"])
                est_flag = True
            return {
                "ok": True,
                "raw_content": parsed["raw_content"],
                "reasoning_field": parsed["reasoning_field"],
                "finish_reason": parsed["finish_reason"],
                "prompt_tokens": parsed["prompt_tokens"],
                "completion_tokens": parsed["completion_tokens"],
                "reasoning_tokens": parsed["reasoning_tokens"],
                "tokens_estimated": est_flag,
                "latency_sec": round(latency, 3),
                "error_type": None,
                "error_message": None,
                "returncode": 0,
            }
        except subprocess.TimeoutExpired:
            latency = time.perf_counter() - t0
            last_err_type = "timeout"
            last_err = f"TimeoutExpired (>{timeout_sec}s)"
            if attempt < max_retries:
                continue
        except FileNotFoundError as exc:
            return {
                "ok": False,
                "raw_content": "",
                "reasoning_field": "",
                "finish_reason": "error",
                "prompt_tokens": estimate_tokens(prompt_text),
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "tokens_estimated": True,
                "latency_sec": round(time.perf_counter() - t0, 3),
                "error_type": "CommandNotFound",
                "error_message": str(exc)[:500],
                "returncode": -1,
            }
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    return {
        "ok": False,
        "raw_content": "",
        "reasoning_field": "",
        "finish_reason": "error",
        "prompt_tokens": estimate_tokens(prompt_text),
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "tokens_estimated": True,
        "latency_sec": 0.0,
        "error_type": last_err_type,
        "error_message": last_err,
        "returncode": -1,
    }


def call_openai_model(
    client: Any,
    model_cfg: Dict[str, Any],
    messages: List[Dict[str, str]],
    sampling: Dict[str, Any],
    max_retries: int = 3,
) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "model": model_cfg["model"],
        "messages": messages,
        "temperature": sampling.get("temperature", 0.6),
        "top_p": sampling.get("top_p", 0.95),
        "max_tokens": sampling.get("max_tokens", 32768),
    }
    extra_body = model_cfg.get("extra_body")
    if extra_body:
        params["extra_body"] = extra_body

    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(**params)
            latency = time.perf_counter() - t0
            choice = resp.choices[0]
            msg = choice.message
            raw_content = getattr(msg, "content", None) or ""
            reasoning_field = getattr(msg, "reasoning_content", None) or ""
            if not reasoning_field and hasattr(msg, "model_extra") and isinstance(msg.model_extra, dict):
                reasoning_field = str(msg.model_extra.get("reasoning_content") or msg.model_extra.get("reasoning") or "")
            usage = getattr(resp, "usage", None)
            prompt_tok = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
            comp_tok = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
            reason_tok = 0
            if usage is not None:
                details = getattr(usage, "completion_tokens_details", None)
                if details is not None:
                    reason_tok = int(getattr(details, "reasoning_tokens", 0) or 0)
            return {
                "ok": True,
                "raw_content": raw_content,
                "reasoning_field": reasoning_field,
                "finish_reason": str(getattr(choice, "finish_reason", "") or ""),
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "reasoning_tokens": reason_tok,
                "tokens_estimated": usage is None,
                "latency_sec": round(latency, 3),
                "error_type": None,
                "error_message": None,
            }
        except Exception as exc:
            last_exc = exc
            err_type = _classify_error_text(str(exc), fallback=type(exc).__name__)
            if err_type == "context_length_exceeded":
                return {
                    "ok": False,
                    "raw_content": "",
                    "reasoning_field": "",
                    "finish_reason": "error",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_tokens": 0,
                    "tokens_estimated": True,
                    "latency_sec": round(time.perf_counter() - t0, 3),
                    "error_type": err_type,
                    "error_message": str(exc)[:500],
                }
            if attempt < max_retries:
                backoff = min(20.0, (2.0 ** attempt) + random.uniform(0, 1.5))
                time.sleep(backoff)

    return {
        "ok": False,
        "raw_content": "",
        "reasoning_field": "",
        "finish_reason": "error",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "tokens_estimated": True,
        "latency_sec": 0.0,
        "error_type": _classify_error_text(str(last_exc), fallback=type(last_exc).__name__) if last_exc else "UnknownError",
        "error_message": str(last_exc)[:500] if last_exc else "",
    }


def call_mock_model(
    model_key: str,
    dataset_name: str,
    item: Dict[str, Any],
    sample_idx: int,
) -> Dict[str, Any]:
    """Deterministic offline mock simulating quantized degradation vs full-precision model."""
    rng = random.Random(f"{model_key}:{dataset_name}:{item['id']}:{sample_idx}")
    is_internal = model_key == "internal"
    if is_internal and dataset_name == "longbench_v2_40" and item.get("length_bucket") == ">200k":
        return {
            "ok": False,
            "raw_content": "",
            "reasoning_field": "",
            "finish_reason": "error",
            "prompt_tokens": item.get("est_tokens", 250000),
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "tokens_estimated": True,
            "latency_sec": 0.25,
            "error_type": "context_length_exceeded",
            "error_message": "MockError: prompt exceeds 200000 token limit",
        }

    if dataset_name == "aime_24_25":
        p_correct = 0.56 if is_internal else 0.78
        if is_internal and rng.random() < 0.14:
            loop = "Wait, let me double check step 3 carefully again. " * 12
            return {
                "ok": True,
                "raw_content": f"<think>{loop}",
                "reasoning_field": "",
                "finish_reason": "length",
                "prompt_tokens": 300,
                "completion_tokens": 32768,
                "reasoning_tokens": 32768,
                "tokens_estimated": False,
                "latency_sec": 12.5,
                "error_type": None,
                "error_message": None,
            }
        ans = item["answer"] if rng.random() < p_correct else str((int(item["answer"]) + 17) % 1000)
        rtok = rng.randint(6000, 14000) if is_internal else rng.randint(4000, 9500)
        return {
            "ok": True,
            "raw_content": f"<think>Step by step derivation ({rtok} tokens).</think>\nFinal Answer: \\boxed{{{ans}}}",
            "reasoning_field": "",
            "finish_reason": "stop",
            "prompt_tokens": 300,
            "completion_tokens": rtok + 40,
            "reasoning_tokens": rtok,
            "tokens_estimated": False,
            "latency_sec": round(rng.uniform(2.0, 6.0), 3),
            "error_type": None,
            "error_message": None,
        }

    if dataset_name in ("gpqa_diamond_60", "longbench_v2_40"):
        if dataset_name == "longbench_v2_40":
            bkt = item.get("length_bucket", "<32k")
            p_map = (
                {"<32k": 0.70, "32k-128k": 0.50, "128k-200k": 0.30, ">200k": 0.0}
                if is_internal
                else {"<32k": 0.80, "32k-128k": 0.70, "128k-200k": 0.60, ">200k": 0.60}
            )
            p_correct = p_map.get(bkt, 0.5)
        else:
            p_correct = 0.62 if is_internal else 0.76
        gold = item["answer"]
        wrong = [c for c in ("A", "B", "C", "D") if c != gold]
        ans = gold if rng.random() < p_correct else rng.choice(wrong)
        rtok = rng.randint(1500, 5000) if is_internal else rng.randint(1200, 3500)
        return {
            "ok": True,
            "raw_content": f"<think>Checking evidence carefully...</think>\nFinal Answer: \\boxed{{{ans}}}",
            "reasoning_field": "",
            "finish_reason": "stop",
            "prompt_tokens": item.get("est_tokens", 800),
            "completion_tokens": rtok + 25,
            "reasoning_tokens": rtok,
            "tokens_estimated": False,
            "latency_sec": round(rng.uniform(1.0, 5.0), 3),
            "error_type": None,
            "error_message": None,
        }

    return {
        "ok": True,
        "raw_content": "<think>Analyzing algorithm...</think>\n```python\nprint('wrong')\n```",
        "reasoning_field": "",
        "finish_reason": "stop",
        "prompt_tokens": 600,
        "completion_tokens": 1800 if is_internal else 1400,
        "reasoning_tokens": 1500 if is_internal else 1100,
        "tokens_estimated": False,
        "latency_sec": round(rng.uniform(1.5, 4.0), 3),
        "error_type": None,
        "error_message": None,
    }


def make_openai_client(model_cfg: Dict[str, Any]) -> Any:
    from openai import OpenAI  # noqa: PLC0415

    api_key = model_cfg.get("api_key", "")
    if not api_key and model_cfg.get("api_key_env"):
        api_key = os.environ.get(model_cfg["api_key_env"], "")
    if not api_key:
        api_key = "EMPTY"
    kwargs: Dict[str, Any] = {
        "base_url": model_cfg["base_url"],
        "api_key": api_key,
        "timeout": model_cfg.get("timeout_sec", 600),
    }
    if model_cfg.get("headers"):
        kwargs["default_headers"] = model_cfg["headers"]
    return OpenAI(**kwargs)


def build_result_record(
    model_key: str,
    model_name: str,
    dataset_name: str,
    item: Dict[str, Any],
    sample_idx: int,
    res: Dict[str, Any],
    code_timeout: float,
) -> Dict[str, Any]:
    final_text, thinking_text, unclosed_think = split_thinking(
        res.get("raw_content", ""), res.get("reasoning_field", "")
    )
    finish_reason = str(res.get("finish_reason") or "")
    is_truncated = (finish_reason == "length") or unclosed_think
    rep_collapsed, rep_reason = detect_repetition_collapse((thinking_text + "\n" + final_text).strip())

    reasoning_tokens = int(res.get("reasoning_tokens", 0) or 0)
    if reasoning_tokens == 0 and thinking_text:
        reasoning_tokens = estimate_tokens(thinking_text)

    if res.get("ok") and not (is_truncated and not final_text):
        is_correct, pred, extra = grade_response(dataset_name, item, final_text, code_timeout=code_timeout)
    else:
        is_correct = False
        pred = None
        extra = {"gold": item.get("answer")} if "answer" in item else {}

    return {
        "model_key": model_key,
        "model_name": model_name,
        "dataset": dataset_name,
        "id": item["id"],
        "sample_idx": sample_idx,
        "is_correct": bool(is_correct),
        "prediction": pred,
        "gold": item.get("answer"),
        "finish_reason": finish_reason,
        "is_truncated": bool(is_truncated),
        "unclosed_think": bool(unclosed_think),
        "is_repetition_collapse": bool(rep_collapsed),
        "repetition_reason": rep_reason,
        "error_type": res.get("error_type"),
        "error_message": res.get("error_message"),
        "prompt_tokens": int(res.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(res.get("completion_tokens", 0) or 0),
        "reasoning_tokens": reasoning_tokens,
        "tokens_estimated": bool(res.get("tokens_estimated", False)),
        "latency_sec": res.get("latency_sec", 0.0),
        "extra": extra,
        "final_excerpt": final_text[:600],
        "thinking_excerpt": thinking_text[-400:] if thinking_text else "",
        "metadata": {
            k: item[k]
            for k in ("subset", "domain", "difficulty", "length_bucket", "est_tokens", "platform", "test_type")
            if k in item
        },
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def eval_single_task(
    model_key: str,
    model_cfg: Dict[str, Any],
    backend: str,
    client: Any,
    dataset_name: str,
    item: Dict[str, Any],
    sample_idx: int,
    sampling: Dict[str, Any],
    out_path: Path,
    mock: bool,
    code_timeout: float,
) -> Dict[str, Any]:
    messages = build_messages(dataset_name, item)
    if mock:
        res = call_mock_model(model_key, dataset_name, item, sample_idx)
    elif backend == "cli":
        res = call_cli_model(model_cfg, messages, sampling)
    else:
        res = call_openai_model(client, model_cfg, messages, sampling)

    record = build_result_record(
        model_key=model_key,
        model_name=model_cfg.get("model", model_key),
        dataset_name=dataset_name,
        item=item,
        sample_idx=sample_idx,
        res=res,
        code_timeout=code_timeout,
    )
    append_jsonl(out_path, record)
    return record


def run_cli_probe(models_cfg: Dict[str, Dict[str, Any]], target_models: List[str], sampling: Dict[str, Any]) -> int:
    probe_prompt = "Compute 6 * 7 and reply ONLY with \\boxed{42}."
    messages = [{"role": "user", "content": probe_prompt}]
    all_ok = True
    for key in target_models:
        mcfg = models_cfg[key]
        backend = get_backend(mcfg)
        safe_print(f"\n=== CLI Probe: [{key}] (backend={backend}, model={mcfg.get('model')}) ===")
        if backend != "cli":
            safe_print("  (skipped: backend is not 'cli')")
            continue
        safe_print(f"  command_template: {mcfg.get('command_template')}")
        safe_print(
            f"  input_mode={mcfg.get('input_mode', 'stdin')}, "
            f"output_mode={mcfg.get('output_mode', 'text')}, "
            f"isolated_cwd={mcfg.get('isolated_cwd', True)}"
        )
        res = call_cli_model(mcfg, messages, sampling, max_retries=1)
        final_text, thinking_text, unclosed = split_thinking(res.get("raw_content", ""), res.get("reasoning_field", ""))
        extracted = extract_aime_answer(final_text)
        passed = bool(res.get("ok") and extracted == "42")
        all_ok = all_ok and passed
        safe_print(f"  ok={res.get('ok')} rc={res.get('returncode')} latency={res.get('latency_sec')}s err={res.get('error_type')}")
        if res.get("error_message"):
            safe_print(f"  error_message: {res['error_message']}")
        safe_print(f"  raw_output_excerpt: {final_text[:300]!r}")
        if thinking_text:
            safe_print(f"  thinking_excerpt: {thinking_text[:150]!r} (unclosed={unclosed})")
        safe_print(f"  extracted_answer={extracted!r} (expected '42') -> {'PASS' if passed else 'FAIL'}")
    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Concurrent dual-model evaluator (codeagent CLI & OpenAI API).")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.example.json", help="Path to JSON config")
    parser.add_argument("--datasets-dir", type=Path, default=ROOT_DIR / "datasets", help="Directory with JSONL datasets")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "results", help="Output directory for results")
    parser.add_argument("--models", nargs="+", help="Subset of model keys from config (e.g. internal external)")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASET_FILES.keys()), help="Subset of datasets to run")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on items per dataset (0 = all)")
    parser.add_argument("--mock", action="store_true", help="Run offline mock mode for smoke testing")
    parser.add_argument("--dry-run", action="store_true", help="Print plan & counts without making calls")
    parser.add_argument("--test-cli", action="store_true", help="Probe configured CLI models with a tiny 6*7 test")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    models_cfg: Dict[str, Dict[str, Any]] = cfg["models"]
    sampling: Dict[str, Any] = cfg.get("sampling", {})
    n_samples_map: Dict[str, int] = cfg.get("n_samples", {})
    code_timeout = float(cfg.get("code_timeout_sec", 5.0))

    target_models = args.models or list(models_cfg.keys())
    target_datasets = args.datasets or list(DATASET_FILES.keys())

    if args.test_cli:
        return run_cli_probe(models_cfg, target_models, sampling)

    plan_lines = []
    for ds_name in target_datasets:
        ds_path = args.datasets_dir / DATASET_FILES[ds_name]
        items = load_jsonl(ds_path)
        if args.limit > 0:
            items = items[: args.limit]
        k = int(n_samples_map.get(ds_name, 1))
        plan_lines.append(f"  - {ds_name}: {len(items)} items x n={k} = {len(items) * k} calls/model")
    safe_print("=== Evaluation Plan ===")
    safe_print(f"Models: {[(m, get_backend(models_cfg[m])) for m in target_models]}")
    safe_print(f"Sampling: {sampling}")
    for ln in plan_lines:
        safe_print(ln)
    if args.dry_run:
        safe_print("(dry-run: exiting without calls)")
        return 0

    for model_key in target_models:
        if model_key not in models_cfg:
            raise ValueError(f"Model key {model_key!r} not found in config models={list(models_cfg.keys())}")
        mcfg = models_cfg[model_key]
        backend = "mock" if args.mock else get_backend(mcfg)
        concurrency = int(mcfg.get("concurrency", cfg.get("concurrency", 4)))
        client = make_openai_client(mcfg) if backend == "openai" else None

        for ds_name in target_datasets:
            ds_path = args.datasets_dir / DATASET_FILES[ds_name]
            items = load_jsonl(ds_path)
            if args.limit > 0:
                items = items[: args.limit]
            k = int(n_samples_map.get(ds_name, 1))
            out_path = args.output_dir / model_key / f"{ds_name}.jsonl"

            done_keys: Set[Tuple[str, int]] = set()
            for row in load_jsonl(out_path):
                done_keys.add((str(row.get("id")), int(row.get("sample_idx", 0))))

            pending: List[Tuple[Dict[str, Any], int]] = []
            for item in items:
                for s_idx in range(k):
                    if (str(item["id"]), s_idx) not in done_keys:
                        pending.append((item, s_idx))

            safe_print(
                f"\n[{model_key}/{backend}] {ds_name}: total={len(items) * k}, "
                f"cached={len(done_keys)}, pending={len(pending)}, concurrency={concurrency}"
            )
            if not pending:
                continue

            done_cnt = 0
            ok_cnt = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                futs = [
                    ex.submit(
                        eval_single_task,
                        model_key,
                        mcfg,
                        backend,
                        client,
                        ds_name,
                        item,
                        s_idx,
                        sampling,
                        out_path,
                        args.mock,
                        code_timeout,
                    )
                    for item, s_idx in pending
                ]
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    done_cnt += 1
                    if rec["is_correct"]:
                        ok_cnt += 1
                    if done_cnt % 10 == 0 or done_cnt == len(pending):
                        safe_print(
                            f"  [{model_key}/{ds_name}] {done_cnt}/{len(pending)} "
                            f"batch_acc={ok_cnt / done_cnt:.1%} "
                            f"(last: {rec['id']}#{rec['sample_idx']} ok={rec['is_correct']} "
                            f"trunc={rec['is_truncated']} err={rec['error_type']})"
                        )

    safe_print("\nEvaluation complete!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
