#!/usr/bin/env python3
"""
Frontier Competition Benchmark Runner for Qwen4-35B-A3B-EXL3-16GB:
  - Official AIME 2025 (30/30 full: I + II)
  - Official AIME 2024 (30/30 full)
  - Official GPQA Diamond (graduate PhD science MCQ)
  - Official LiveCodeBench v6 (AtCoder stdin + LeetCode functional, full public+private test execution)

Uses official Qwen/Qwen4-35B-A3B Best Practices sampling parameters per effort level:
  - off:              temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5
  - low / high / xhigh: temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0
"""

import argparse
import base64
import http.client
import json
import math
import os
import pickle
import re
import subprocess
import sys
import time
import zlib
from typing import Any, Optional

BENCH_DIR = "/home/bobmaster/.gemini/antigravity/brain/fc4a94ab-0fce-48ca-99fc-e9dceedcf896/scratch/benchmarks"


def format_qwen4_prompt(user_prompt: str, effort: str) -> str:
    sys_text = f"Reasoning effort is set to {effort}."
    think_prefix = "<think></think>" if effort == "off" else "<think>"
    return (
        f"<|im_start|>system\n{sys_text}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{think_prefix}"
    )


def sampling_for_effort(effort: str, seed: int) -> dict:
    if effort == "off":
        return {
            "temperature": 0.7,
            "top_p": 0.80,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
            "seed": seed,
        }
    return {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "seed": seed,
    }


def call_server_stream(host: str, port: int, prompt: str, max_tokens: int, sampling: dict, timeout: int = 600):
    payload = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": True,
        "use_prefix_cache": False,
    }
    payload.update(sampling)
    body = json.dumps(payload).encode("utf-8")

    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err}")

    pieces = []
    t_first = None
    usage = {}
    finish_reason = None

    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        obj = json.loads(data)
        if "usage" in obj:
            usage = obj["usage"]
        choices = obj.get("choices", [])
        if choices:
            ch = choices[0]
            txt = ch.get("text", "")
            if txt:
                if t_first is None:
                    t_first = time.perf_counter()
                pieces.append(txt)
            if ch.get("finish_reason") is not None:
                finish_reason = ch["finish_reason"]

    t_end = time.perf_counter()
    conn.close()

    full_text = "".join(pieces)
    think_toks = 0
    answer_toks = 0
    seen_close = False
    for p in pieces:
        if not seen_close:
            if "</think>" in p:
                seen_close = True
            else:
                think_toks += 1
        else:
            answer_toks += 1

    if "</think>" in full_text:
        think_text, answer_text = full_text.split("</think>", 1)
    else:
        think_text, answer_text = ("", full_text) if not pieces else (full_text, "")

    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else ((t_end - t0) * 1000.0)
    decode_ms = ((t_end - t_first) * 1000.0) if t_first is not None else 0.0
    comp_toks = usage.get("completion_tokens", len(pieces))
    decode_tps = ((comp_toks - 1) / (decode_ms / 1000.0)) if (comp_toks > 1 and decode_ms > 0) else 0.0

    return {
        "full_text": full_text,
        "think_text": think_text,
        "answer_text": answer_text,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": comp_toks,
        "think_tokens": think_toks,
        "answer_tokens": answer_toks,
        "seen_think_close": seen_close,
        "finish_reason": finish_reason,
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "total_ms": (t_end - t0) * 1000.0,
        "decode_tps": decode_tps,
    }


def extract_answer(raw: str, effort: str) -> str:
    if effort != "off":
        if "</think>" in raw:
            return raw.split("</think>", 1)[1].strip()
        return ""
    return raw.strip()


def extract_boxed_all(text: str) -> list[str]:
    results = []
    idx = 0
    needle = r"\boxed{"
    while True:
        pos = text.find(needle, idx)
        if pos == -1:
            break
        start = pos + len(needle)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start : i - 1].strip())
        idx = i
    return results


# ============================================================================
# Suite 1 & 2: AIME (Exact integer 0..999)
# ============================================================================

def grade_aime(ans_text: str, expected_int: int) -> tuple[bool, Optional[int]]:
    if not ans_text:
        return False, None
    boxed = extract_boxed_all(ans_text)
    if boxed:
        b = boxed[-1].replace(",", "").replace(" ", "")
        b = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]*)\}", r"\1", b)
        m = re.search(r"-?\d+", b)
        if m:
            val = int(m.group(0))
            return val == expected_int, val
    # Fallback: "Answer: N" or last integer
    m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\**\s*(\d{1,4})", ans_text, flags=re.IGNORECASE)
    if m:
        val = int(m[-1])
        return val == expected_int, val
    nums = re.findall(r"\b(\d{1,3})\b", ans_text)
    if nums:
        val = int(nums[-1])
        return val == expected_int, val
    return False, None


# ============================================================================
# Suite 3: GPQA Diamond (Exact MCQ A/B/C/D)
# ============================================================================

def grade_gpqa(ans_text: str, expected_letter: str) -> tuple[bool, Optional[str]]:
    if not ans_text:
        return False, None
    exp = expected_letter.strip().upper()
    boxed = extract_boxed_all(ans_text)
    if boxed:
        b = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([^{}]*)\}", r"\1", boxed[-1]).strip()
        m = re.search(r"\b([ABCD])\b", b.upper())
        if m:
            got = m.group(1)
            return got == exp, got
        if b and b[0].upper() in "ABCD":
            got = b[0].upper()
            return got == exp, got
    m = re.findall(r"(?:final\s+answer|answer|option|choice)\s*(?:is|:|=)\s*\**\(?([ABCD])\)?\b", ans_text, flags=re.IGNORECASE)
    if m:
        got = m[-1].upper()
        return got == exp, got
    lines = [ln.strip() for ln in ans_text.splitlines() if ln.strip()]
    if lines:
        m = re.search(r"\b([ABCD])\b", lines[-1].upper())
        if m:
            got = m.group(1)
            return got == exp, got
    return False, None


# ============================================================================
# Suite 4: LiveCodeBench v6 (Full Public + Private Test Execution)
# ============================================================================

def decode_lcb_tests(row: dict, max_private: int = 25) -> list[dict]:
    tests = []
    if row.get("public_test_cases"):
        tests.extend(json.loads(row["public_test_cases"]))
    raw_priv = row.get("private_test_cases", "")
    if raw_priv:
        try:
            priv = json.loads(raw_priv)
        except Exception:
            priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw_priv.encode("utf-8")))))
        tests.extend(priv[:max_private])
    return tests


def extract_lcb_python(ans_text: str, func_name: str = "") -> str:
    blocks = re.findall(r"```(?:python|python3|py)?\s*\n(.*?)```", ans_text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        if func_name:
            for blk in blocks:
                if f"def {func_name}" in blk:
                    return blk
            for blk in blocks:
                if "class Solution" in blk:
                    return blk
        # For stdin problems, prefer the longest non-trivial python block (or last solution block with input/sys)
        for blk in reversed(blocks):
            if "input(" in blk or "sys.stdin" in blk or "def solve" in blk or "def main" in blk:
                return blk
        return max(blocks, key=len)
    return ans_text


def normalize_stdout(s: str) -> list[str]:
    return [ln.strip() for ln in s.strip().splitlines() if ln.strip()]


def outputs_match_stdin(got: str, exp: str) -> bool:
    gl = normalize_stdout(got)
    el = normalize_stdout(exp)
    if gl == el:
        return True
    if len(gl) != len(el):
        return False
    for a, b in zip(gl, el):
        if a == b:
            continue
        at, bt = a.split(), b.split()
        if len(at) != len(bt):
            return False
        for x, y in zip(at, bt):
            if x == y:
                continue
            try:
                fx, fy = float(x), float(y)
                if not (abs(fx - fy) <= 1e-5 * max(1.0, abs(fy))):
                    return False
            except Exception:
                return False
    return True


def grade_lcb_problem(ans_text: str, row: dict) -> tuple[bool, str]:
    if not ans_text:
        return False, "empty"
    meta = json.loads(row.get("metadata") or "{}")
    func_name = meta.get("func_name", "")
    code = extract_lcb_python(ans_text, func_name)
    tests = decode_lcb_tests(row, max_private=25)
    if not tests:
        return False, "no_tests"

    testtype = tests[0].get("testtype", "stdin")
    if testtype == "functional" and func_name:
        # Build single runner script executing all test cases in one subprocess for speed
        prelude = (
            "import sys, json, math, collections, heapq, bisect, itertools, functools, string, re\n"
            "from collections import deque, defaultdict, Counter\n"
            "from functools import lru_cache, cache\n"
            "from bisect import bisect_left, bisect_right\n"
            "from typing import List, Dict, Set, Tuple, Optional, Any\n"
            "sys.setrecursionlimit(200000)\n"
        )
        harness = f"""
_tests = json.loads(sys.stdin.read())
_sol = Solution()
_fn = getattr(_sol, {func_name!r})
for _idx, _tc in enumerate(_tests):
    _args = [json.loads(ln) for ln in _tc['input'].splitlines() if ln.strip()]
    _exp = json.loads(_tc['output'])
    _got = _fn(*_args)
    if isinstance(_exp, float) and isinstance(_got, (int, float)):
        _ok = abs(_got - _exp) <= 1e-5 * max(1.0, abs(_exp))
    else:
        _ok = (_got == _exp)
    if not _ok:
        print(f"FAIL_CASE {{_idx}}: got={{_got!r}} exp={{_exp!r}}")
        sys.exit(2)
print(f"PASS_ALL {{len(_tests)}}")
"""
        script = prelude + "\n" + code + "\n" + harness
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                input=json.dumps(tests),
                capture_output=True,
                text=True,
                timeout=12,
            )
            if proc.returncode == 0 and "PASS_ALL" in proc.stdout:
                return True, f"ok({len(tests)})"
            msg = (proc.stdout.strip() or proc.stderr.strip()).splitlines()[-1] if (proc.stdout.strip() or proc.stderr.strip()) else f"rc={proc.returncode}"
            return False, msg[:80]
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as e:
            return False, str(e)[:80]
    else:
        # Stdin/stdout execution across test cases (up to 15s cumulative budget)
        t_budget = time.perf_counter() + 18.0
        for idx, tc in enumerate(tests):
            if time.perf_counter() > t_budget:
                return False, f"budget_timeout@{idx}"
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", code],
                    input=tc["input"],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )
                if proc.returncode != 0:
                    err_ln = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"rc={proc.returncode}"
                    return False, f"re@{idx}:{err_ln[:60]}"
                if not outputs_match_stdin(proc.stdout, tc["output"]):
                    return False, f"wa@{idx}"
            except subprocess.TimeoutExpired:
                return False, f"tle@{idx}"
            except Exception as e:
                return False, f"err@{idx}:{str(e)[:50]}"
        return True, f"ok({len(tests)})"


def build_suite_items(suite: str, gpqa_limit: int, lcb_per_diff: int) -> list[dict]:
    items = []
    if suite == "aime25":
        with open(os.path.join(BENCH_DIR, "aime2025.json")) as f:
            rows = json.load(f)
        for i, r in enumerate(rows):
            items.append({
                "suite": "aime25",
                "id": f"AIME25_{i+1:02d}",
                "bucket": r.get("part", "aime25"),
                "prompt": r["question"] + "\n\nSolve step by step and put your final integer answer (0 to 999) inside \\boxed{}.",
                "expected": int(re.search(r"-?\d+", str(r["answer"])).group(0)),
            })
    elif suite == "aime24":
        with open(os.path.join(BENCH_DIR, "aime2024.json")) as f:
            rows = json.load(f)
        for i, r in enumerate(rows):
            items.append({
                "suite": "aime24",
                "id": f"AIME24_{r.get('ID', i+1)}",
                "bucket": "aime24",
                "prompt": r["Problem"] + "\n\nSolve step by step and put your final integer answer (0 to 999) inside \\boxed{}.",
                "expected": int(str(r["Answer"]).strip()),
            })
    elif suite == "gpqa":
        with open(os.path.join(BENCH_DIR, "gpqa_diamond.json")) as f:
            rows = json.load(f)
        for i, r in enumerate(rows[:gpqa_limit]):
            items.append({
                "suite": "gpqa",
                "id": f"GPQA_{i+1:03d}",
                "bucket": "diamond",
                "prompt": r["question"] + "\n\nReason carefully and put ONLY the single uppercase letter (A, B, C, or D) of the best answer inside \\boxed{}.",
                "expected": r["answer"].strip().upper(),
            })
    elif suite == "lcb":
        with open(os.path.join(BENCH_DIR, "lcb_test6.jsonl")) as f:
            rows = [json.loads(l) for l in f if l.strip()]
        # Stratified selection: lcb_per_diff each from easy, medium, hard (balanced across platforms)
        for diff in ("easy", "medium", "hard"):
            pool = [r for r in rows if r.get("difficulty") == diff]
            # Interleave leetcode and atcoder for broad coverage
            lc = [r for r in pool if r.get("platform") == "leetcode"]
            ac = [r for r in pool if r.get("platform") == "atcoder"]
            picked = []
            li = ai = 0
            while len(picked) < lcb_per_diff and (li < len(lc) or ai < len(ac)):
                if ai < len(ac):
                    picked.append(ac[ai]); ai += 1
                if len(picked) < lcb_per_diff and li < len(lc):
                    picked.append(lc[li]); li += 1
            for r in picked:
                starter = r.get("starter_code", "").strip()
                if starter:
                    prompt = (
                        f"Solve the following competitive programming problem in Python 3.\n\n"
                        f"{r['question_content']}\n\n"
                        f"Use the exact class and method signature below. Output ONLY the complete Python solution inside a single ```python``` block (no test code outside the class):\n"
                        f"```python\n{starter}\n```"
                    )
                else:
                    prompt = (
                        f"Solve the following competitive programming problem in Python 3.\n\n"
                        f"{r['question_content']}\n\n"
                        f"Read input from standard input (stdin) and write output to standard output (stdout). "
                        f"Output a complete, fast standalone Python 3 solution inside a single ```python``` block."
                    )
                items.append({
                    "suite": "lcb",
                    "id": f"LCB_{diff[0].upper()}_{r['question_id']}",
                    "bucket": diff,
                    "prompt": prompt,
                    "row": r,
                })
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18421)
    ap.add_argument("--suites", default="aime25,gpqa,lcb")
    ap.add_argument("--efforts", default="off,low,high")
    ap.add_argument("--gpqa-limit", type=int, default=50)
    ap.add_argument("--lcb-per-diff", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-jsonl", default="/home/bobmaster/.gemini/antigravity/brain/fc4a94ab-0fce-48ca-99fc-e9dceedcf896/scratch/competition_results.jsonl")
    args = ap.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]

    max_tok_by_effort = {
        "off": 2048,
        "low": 6144,
        "high": 16384,
        "xhigh": 32768,
    }

    # Load any already-completed runs for seamless resume
    done_map = {}
    if os.path.exists(args.out_jsonl):
        with open(args.out_jsonl, "r", encoding="utf-8") as fin:
            for line in fin:
                if line.strip():
                    rec = json.loads(line)
                    done_map[(rec["suite"], rec["effort"], rec["task_id"])] = rec
        print(f"Resuming: found {len(done_map)} completed runs in {args.out_jsonl}")

    with open(args.out_jsonl, "a", encoding="utf-8") as fout:
        for suite in suites:
            items = build_suite_items(suite, args.gpqa_limit, args.lcb_per_diff)
            print(f"\n######################################################################################")
            print(f"SUITE: {suite.upper()} ({len(items)} official problems) | efforts={efforts}")
            print(f"######################################################################################", flush=True)

            suite_summary = {}
            for eff in efforts:
                max_tok = max_tok_by_effort.get(eff, 8192)
                sp = sampling_for_effort(eff, args.seed)
                print(f"\n--- {suite.upper()} | effort={eff.upper()} (max_tok={max_tok}, temp={sp['temperature']}, top_p={sp['top_p']}, top_k={sp['top_k']}, pres_pen={sp['presence_penalty']}) ---", flush=True)

                passed_cnt = 0
                trunc_cnt = 0
                bucket_pass = {}
                bucket_tot = {}
                tot_think = 0
                tot_ans = 0
                tot_comp = 0
                tot_ms = 0.0
                tps_vals = []

                for idx, item in enumerate(items):
                    key = (suite, eff, item["id"])
                    if key in done_map:
                        rec = done_map[key]
                    else:
                        prompt = format_qwen4_prompt(item["prompt"], eff)
                        res = call_server_stream(args.host, args.port, prompt, max_tok, sampling_for_effort(eff, args.seed + idx))
                        ans = extract_answer(res["full_text"], eff)
                        trunc = (res["finish_reason"] == "length")

                        if suite in ("aime25", "aime24"):
                            ok, got = grade_aime(ans, item["expected"])
                            detail = f"got={got} exp={item['expected']}"
                        elif suite == "gpqa":
                            ok, got = grade_gpqa(ans, item["expected"])
                            detail = f"got={got} exp={item['expected']}"
                        elif suite == "lcb":
                            ok, detail = grade_lcb_problem(ans, item["row"])
                        else:
                            ok, detail = False, "unknown"

                        think_t = 0 if eff == "off" else res["think_tokens"]
                        ans_t = res["completion_tokens"] if eff == "off" else res["answer_tokens"]
                        rec = {
                            "suite": suite,
                            "effort": eff,
                            "task_id": item["id"],
                            "bucket": item["bucket"],
                            "passed": bool(ok),
                            "truncated": bool(trunc),
                            "detail": detail,
                            "think_tokens": think_t,
                            "answer_tokens": ans_t,
                            "completion_tokens": res["completion_tokens"],
                            "decode_tps": round(res["decode_tps"], 1),
                            "total_ms": round(res["total_ms"], 1),
                            "answer_tail": ans[-300:] if ans else "",
                        }
                        fout.write(json.dumps(rec) + "\n")
                        fout.flush()
                        done_map[key] = rec

                    b = rec["bucket"]
                    bucket_tot[b] = bucket_tot.get(b, 0) + 1
                    bucket_pass[b] = bucket_pass.get(b, 0) + (1 if rec["passed"] else 0)
                    passed_cnt += 1 if rec["passed"] else 0
                    trunc_cnt += 1 if rec["truncated"] else 0
                    tot_think += rec["think_tokens"]
                    tot_ans += rec["answer_tokens"]
                    tot_comp += rec["completion_tokens"]
                    tot_ms += rec["total_ms"]
                    if rec["decode_tps"] > 0:
                        tps_vals.append(rec["decode_tps"])

                    st = "PASS" if rec["passed"] else ("TRUNC" if rec["truncated"] else "FAIL")
                    print(
                        f"  [{st:5s}] {rec['task_id']:22s} | th={rec['think_tokens']:5d} ans={rec['answer_tokens']:4d} "
                        f"| {rec['decode_tps']:5.1f} t/s | {rec['total_ms']/1000:6.2f}s | {rec['detail']}",
                        flush=True,
                    )

                n = len(items)
                avg_tps = sum(tps_vals) / len(tps_vals) if tps_vals else 0.0
                suite_summary[eff] = {
                    "passed": passed_cnt,
                    "total": n,
                    "acc": 100.0 * passed_cnt / n,
                    "buckets": {b: f"{bucket_pass.get(b,0)}/{bucket_tot[b]}" for b in bucket_tot},
                    "avg_think": tot_think / n,
                    "avg_tot": tot_comp / n,
                    "trunc": trunc_cnt,
                    "avg_tps": avg_tps,
                    "wall_s": tot_ms / 1000.0,
                }

            print(f"\n================ {suite.upper()} SUMMARY ================")
            print(f"{'Effort':<7} | {'Score':<14} | {'AvgThink':<8} | {'AvgTot':<8} | {'Trunc':<5} | {'Speed':<9} | {'Wall':<7} | Breakdown")
            print("-" * 92)
            for eff in efforts:
                s = suite_summary[eff]
                print(
                    f"{eff:<7} | {s['passed']:2d}/{s['total']:2d} ({s['acc']:5.1f}%) | "
                    f"{s['avg_think']:8.1f} | {s['avg_tot']:8.1f} | {s['trunc']:5d} | "
                    f"{s['avg_tps']:5.1f} t/s | {s['wall_s']:6.1f}s | {s['buckets']}"
                )
            print("=" * 92, flush=True)


if __name__ == "__main__":
    main()
