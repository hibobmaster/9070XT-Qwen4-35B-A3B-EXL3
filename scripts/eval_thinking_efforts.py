#!/usr/bin/env python3
"""
Multi-Domain Reasoning-Effort Benchmark Suite for Qwen4-35B-A3B-EXL3-16GB.
Evaluates Qwen4 across reasoning efforts (off, low, high, xhigh) on 32 automatically-graded tasks:
  - 10 Competition / Multi-Step Math tasks
  -  8 Logic, Deduction & Counting Traps
  -  8 Execution-Verified Python Algorithmic Coding tasks
  -  6 Tool-Calling, Factual/Engram & Structured JSON tasks
"""

import argparse
import http.client
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable, Optional


def format_qwen4_prompt(user_prompt: str, effort: str, extra_system: str = "") -> str:
    sys_text = f"Reasoning effort is set to {effort}."
    if extra_system:
        sys_text += "\n\n" + extra_system
    think_prefix = "<think></think>" if effort == "off" else "<think>"
    return (
        f"<|im_start|>system\n{sys_text}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{think_prefix}"
    )


def call_server_stream(host: str, port: int, prompt: str, max_tokens: int, sampling: dict, timeout: int = 300, model: str = ""):
    payload_dict = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": True,
        "use_prefix_cache": False,
    }
    if model:
        payload_dict["model"] = model
    payload_dict.update(sampling)
    body = json.dumps(payload_dict).encode("utf-8")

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
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        obj = json.loads(payload)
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
    # Count tokens before and after </think> using streamed pieces (1 piece = 1 token!)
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
        # For effort=off, </think> was already in the prompt, so entire output is answer!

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


# ============================================================================
# Automatic Graders
# ============================================================================

def extract_final_answer_text(raw: str, effort: str) -> str:
    if effort != "off":
        if "</think>" in raw:
            return raw.split("</think>", 1)[1].strip()
        return ""  # Ran out of tokens before closing </think>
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


def parse_latex_number(s: str) -> Optional[float]:
    s = s.strip()
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "")
    # Remove trailing units like \text{ hours}, \text{ km/h}, etc.
    s = re.sub(r"\\text\{[^{}]*\}", "", s)
    s = re.sub(r"\\mathrm\{[^{}]*\}", "", s)
    s = s.replace("\\left", "").replace("\\right", "").replace(" ", "")
    # Mixed number: e.g. 4\frac{3}{4} or -4\frac{3}{4}
    m = re.match(r"^(-?\d+)\\(?:d|t)?frac\{(\d+)\}\{(\d+)\}$", s)
    if m:
        whole = int(m.group(1))
        num, den = int(m.group(2)), int(m.group(3))
        if den != 0:
            sign = -1 if m.group(1).startswith("-") else 1
            return whole + sign * (num / den)
    # Single LaTeX fraction: \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b}, or \frac16
    m = re.search(r"(-?)\\(?:d|t)?frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if m:
        sign = -1.0 if m.group(1) == "-" else 1.0
        den = float(m.group(3))
        if den != 0:
            return sign * float(m.group(2)) / den
    # Plain fraction a/b
    m = re.search(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", s)
    if m:
        den = float(m.group(2))
        if den != 0:
            return float(m.group(1)) / den
    # Plain integer/decimal
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if m:
        return float(m.group(0))
    return None


def grade_numeric(expected: float, tol: float = 1e-4) -> Callable[[str], bool]:
    def _check(ans: str) -> bool:
        if not ans:
            return False
        # Priority 1: nested-brace \boxed{...}
        boxed = extract_boxed_all(ans)
        for b in reversed(boxed):
            val = parse_latex_number(b)
            if val is not None and abs(val - expected) <= tol:
                return True
        if boxed:
            # If model explicitly boxed a single parseable value and it's wrong, fail
            val = parse_latex_number(boxed[-1])
            if val is not None:
                return False
        # Priority 2: explicit Answer:/FINAL: line
        m = re.findall(r"(?:FINAL|Answer|answer)\s*[:=]\s*([^\n]+)", ans)
        if m:
            val = parse_latex_number(m[-1])
            if val is not None:
                return abs(val - expected) <= tol
        # Priority 3: last number in text
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?", ans)
        if nums:
            val = parse_latex_number(nums[-1])
            if val is not None:
                return abs(val - expected) <= tol
        return False
    return _check


def grade_exact_word(expected_words) -> Callable[[str], bool]:
    if isinstance(expected_words, str):
        expected_words = [expected_words]
    expected_lower = [w.lower() for w in expected_words]

    def _check(ans: str) -> bool:
        if not ans:
            return False
        boxed = extract_boxed_all(ans)
        if boxed:
            b = re.sub(r"\\(?:text|textbf|mathrm)\{([^{}]*)\}", r"\1", boxed[-1]).strip().lower()
            for w in expected_lower:
                if b == w or re.search(rf"\b{re.escape(w)}\b", b):
                    return True
            return False
        m = re.findall(r"(?:FINAL|Answer)\s*[:=]\s*\**\s*([A-Za-z0-9 ,\-]+)", ans)
        if m:
            tail = m[-1].strip().lower()
            for w in expected_lower:
                if re.search(rf"\b{re.escape(w)}\b", tail):
                    return True
        lines = [ln.strip().lower() for ln in ans.splitlines() if ln.strip()]
        if lines:
            last = lines[-1]
            for w in expected_lower:
                if re.search(rf"\b{re.escape(w)}\b", last):
                    return True
        return False
    return _check


def extract_python_code(ans: str, symbol: str = "") -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", ans, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        if symbol:
            # Prefer the code block defining the target function or class!
            for blk in blocks:
                if re.search(rf"\b(?:def|class)\s+{re.escape(symbol)}\b", blk):
                    return blk
        # Otherwise prefer the first block with a def or class
        for blk in blocks:
            if re.search(r"\b(?:def|class)\s+\w+", blk):
                return blk
        return blocks[0]
    return ans


def grade_python(test_harness: str, symbol: str = "") -> Callable[[str], bool]:
    def _check(ans: str) -> bool:
        if not ans:
            return False
        code = extract_python_code(ans, symbol)
        script = code + "\n\n" + test_harness + "\nprint('ALL_TESTS_PASSED')\n"
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return proc.returncode == 0 and "ALL_TESTS_PASSED" in proc.stdout
        except Exception:
            return False
    return _check


def parse_qwen4_tool_calls(ans: str):
    calls = []
    for block in re.findall(r"<tool_call>(.*?)</tool_call>", ans, flags=re.DOTALL):
        fn_m = re.search(r"<function=([^>\s]+)>", block)
        if not fn_m:
            continue
        fn_name = fn_m.group(1).strip()
        params = {}
        for pm in re.finditer(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", block, flags=re.DOTALL):
            params[pm.group(1).strip()] = pm.group(2).strip()
        calls.append((fn_name, params))
    return calls


# ============================================================================
# 32-Task Multi-Domain Benchmark Suite
# ============================================================================

TOOLS_MULTI_SYS = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
    '{"type":"function","function":{"name":"get_weather","description":"Get current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}}\n'
    '{"type":"function","function":{"name":"search_flights","description":"Search flights between airports","parameters":{"type":"object","properties":{"origin":{"type":"string"},"destination":{"type":"string"},"date":{"type":"string"},"passengers":{"type":"integer"}},"required":["origin","destination","date"]}}}\n'
    '{"type":"function","function":{"name":"convert_currency","description":"Convert an amount between two currencies","parameters":{"type":"object","properties":{"amount":{"type":"number"},"from_currency":{"type":"string"},"to_currency":{"type":"string"}},"required":["amount","from_currency","to_currency"]}}}\n'
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
)


@dataclass
class Task:
    id: str
    category: str
    prompt: str
    grader: Callable[[str], bool]
    extra_system: str = ""


def build_tasks() -> list[Task]:
    tasks: list[Task] = []

    # ---- 1. MATH (10 challenging problems) ----
    tasks.append(Task(
        "M01_pipes", "math",
        "Pipe A can fill a tank in 6 hours, Pipe B can fill it in 9 hours, and Drain C can empty a full tank in 18 hours. "
        "Pipe A runs alone for 1 hour, then Pipe B and Drain C are both opened alongside Pipe A until the tank is full. "
        "How many total hours from the very start does it take to fill the tank? Give the exact number in \\boxed{}.",
        grade_numeric(4.75, 1e-3),
        # Check: 1 hr of A = 1/6. Remaining = 5/6. Combined rate = 1/6 + 1/9 - 1/18 = 4/18 = 2/9 per hr.
        # Extra time = (5/6)/(2/9) = 45/12 = 3.75 hr. Total = 1 + 3.75 = 4.75 hours!
    ))
    tasks.append(Task(
        "M02_modexp", "math",
        "Compute the remainder when 7^100 is divided by 13. Put the final integer inside \\boxed{}.",
        grade_numeric(9.0),
        # Check: 7^12 = 1 mod 13 (Fermat). 100 = 8*12 + 4. 7^4 = 49^2 = 10^2 = 100 = 9 mod 13!
    ))
    tasks.append(Task(
        "M03_crt", "math",
        "Find the smallest positive integer x strictly greater than 100 such that: "
        "x ≡ 2 (mod 3), x ≡ 3 (mod 5), and x ≡ 2 (mod 7). Put the final integer inside \\boxed{}.",
        grade_numeric(128.0),
        # Check: base solution x=23 (23%3=2, 23%5=3, 23%7=2). LCM(3,5,7)=105. 23 + 105 = 128!
    ))
    tasks.append(Task(
        "M04_inradius", "math",
        "A triangle has side lengths 13, 14, and 15. Find the radius of its inscribed circle (inradius). "
        "Put the exact number inside \\boxed{}.",
        grade_numeric(4.0),
        # Check: s = 21, Area = sqrt(21*8*7*6) = sqrt(7056) = 84. r = Area / s = 84 / 21 = 4!
    ))
    tasks.append(Task(
        "M05_inclusion_exclusion", "math",
        "How many integers from 1 to 200 inclusive are divisible by NEITHER 3 NOR 5? Put the exact integer inside \\boxed{}.",
        grade_numeric(107.0),
        # Check: div3=66, div5=40, div15=13 -> div 3 or 5 = 66+40-13=93. Neither = 200-93 = 107!
    ))
    tasks.append(Task(
        "M06_mixture", "math",
        "A vessel contains 100 liters of pure milk. 20 liters of milk are removed and replaced with 20 liters of water. "
        "This exact process (remove 20 liters of the uniform mixture and replace with 20 liters of water) is performed "
        "TWO more times (for 3 total operations). How many liters of pure milk remain? Give the exact decimal inside \\boxed{}.",
        grade_numeric(51.2, 1e-3),
        # Check: 100 * (0.8)^3 = 51.2!
    ))
    tasks.append(Task(
        "M07_combinatorics", "math",
        "From a group of 6 men and 5 women, a committee of 4 people is chosen at random. "
        "How many different committees have AT LEAST 2 women? Put the exact integer inside \\boxed{}.",
        grade_numeric(215.0),
        # Check: C(5,2)*C(6,2) + C(5,3)*C(6,1) + C(5,4)*C(6,0) = 10*15 + 10*6 + 5*1 = 150 + 60 + 5 = 215!
    ))
    tasks.append(Task(
        "M08_factorial_twos", "math",
        "What is the largest integer k such that 2^k divides 50! (50 factorial)? Put the integer inside \\boxed{}.",
        grade_numeric(47.0),
        # Check: floor(50/2)+floor(50/4)+floor(50/8)+floor(50/16)+floor(50/32) = 25+12+6+3+1 = 47!
    ))
    tasks.append(Task(
        "M09_diophantine", "math",
        "How many pairs of positive integers (x, y) satisfy 3x + 5y = 100? Put the exact integer inside \\boxed{}.",
        grade_numeric(6.0),
        # Check: 3x = 100 - 5y > 0 -> y in [1..19], 100-5y ≡ 0 mod 3 -> 1 - 2y ≡ 0 -> 2y ≡ 1 -> y ≡ 2 mod 3.
        # y in {2, 5, 8, 11, 14, 17} -> 6 pairs!
    ))
    tasks.append(Task(
        "M10_probability", "math",
        "Two fair 6-sided dice are rolled. What is the probability that the sum of the two dice is a prime number? "
        "Express your answer as a simplified fraction a/b inside \\boxed{}.",
        grade_numeric(5.0 / 12.0, 1e-4),
        # Check: prime sums: 2(1), 3(2), 5(4), 7(6), 11(2) -> total = 15/36 = 5/12!
    ))
    tasks.append(Task(
        "M11_aime_divisors", "math",
        "How many positive integers n <= 1000 have an ODD number of positive divisors and are NOT divisible by 3? "
        "Put the exact integer inside \\boxed{}.",
        grade_numeric(21.0),
    ))
    tasks.append(Task(
        "M12_expected_HH", "math",
        "A fair coin is flipped repeatedly until two consecutive Heads (HH) appear. "
        "What is the expected total number of coin flips? Put the exact number inside \\boxed{}.",
        grade_numeric(6.0),
    ))
    tasks.append(Task(
        "M13_grid_avoid", "math",
        "How many shortest lattice paths from (0, 0) to (6, 5) (moving only Right or Up by 1 unit each step) "
        "do NOT pass through the point (3, 2)? Put the exact integer inside \\boxed{}.",
        grade_numeric(262.0),
    ))
    tasks.append(Task(
        "M14_vieta_cubes", "math",
        "Let r, s, t be the three roots of x^3 - 6x^2 + 11x - 7 = 0. "
        "Compute the exact value of r^3 + s^3 + t^3. Put the exact integer inside \\boxed{}.",
        grade_numeric(39.0),
    ))
    tasks.append(Task(
        "M15_aime_div_poly", "math",
        "Find the sum of all positive integers n such that (n^2 + 12n + 47) is divisible by (n + 3). "
        "Put the exact integer inside \\boxed{}.",
        grade_numeric(27.0),
    ))
    tasks.append(Task(
        "M16_aime_base_rev", "math",
        "Find the positive integer N whose 3-digit base-7 representation (abc)_7 (with a >= 1, c >= 1) "
        "has its digits reversed in base 9, i.e., N = (cba)_9. Put the base-10 integer N inside \\boxed{}.",
        grade_numeric(248.0),
    ))
    tasks.append(Task(
        "M17_derangements", "math",
        "Five people each write their name on a card, place all 5 cards in a hat, and each randomly draws one card. "
        "In how many ways can NO person draw their own card? Put the exact integer inside \\boxed{}.",
        grade_numeric(44.0),
    ))
    tasks.append(Task(
        "M18_recurrence", "math",
        "A sequence satisfies a_0 = 1, a_1 = 2, and a_n = 3*a_{n-1} - 2*a_{n-2} + 1 for all n >= 2. "
        "Compute a_10. Put the exact integer inside \\boxed{}.",
        grade_numeric(2037.0),
    ))

    # ---- 2. LOGIC, DEDUCTION & COUNTING TRAPS (8 problems) ----
    tasks.append(Task(
        "L01_knights_knaves", "logic",
        "On an island, Knights always tell the truth and Knaves always lie. You meet two inhabitants, Alice and Bob.\n"
        "Alice says: 'At least one of us is a Knave.'\n"
        "What are Alice and Bob? Answer with exactly one of: 'Alice Knight, Bob Knave', 'Alice Knave, Bob Knight', "
        "'Both Knights', or 'Both Knaves' inside \\boxed{}.",
        grade_exact_word(["alice knight, bob knave"]),
        # Check: If Alice were Knave, statement would be TRUE (contradiction). So Alice is Knight -> statement true -> Bob is Knave!
    ))
    tasks.append(Task(
        "L02_ordering", "logic",
        "Five friends (Ana, Ben, Cleo, Dan, Eva) sit in a row of seats numbered 1 to 5 from left to right:\n"
        "1. Ben is NOT at either end (not 1 or 5).\n"
        "2. Cleo sits immediately to the right of Ana.\n"
        "3. Dan is in seat 5.\n"
        "4. Eva sits immediately to the left of Ben.\n"
        "Who sits in seat 3? Put only the person's name inside \\boxed{}.",
        grade_exact_word("Ana"),
        # Check: Dan=5. Seats 1..4 must hold (Eva, Ben) and (Ana, Cleo) as adjacent pairs.
        # Ben != 1 and Ben != 5. If (Ana, Cleo)=(1,2) and (Eva, Ben)=(3,4) -> Ben=4 ok! Wait: can (Eva, Ben)=(1,2) and (Ana, Cleo)=(3,4)?
        # YES! Wait — both (Ana,Cleo,Eva,Ben,Dan) AND (Eva,Ben,Ana,Cleo,Dan) satisfy all 4!
        # Let's make it UNIQUE by adding: "5. Eva is in seat 1." -> Then Eva=1, Ben=2, Ana=3, Cleo=4, Dan=5 -> Seat 3 = Ana!
    ))
    # Fix L02 to be strictly unique!
    tasks[-1] = Task(
        "L02_ordering", "logic",
        "Five friends (Ana, Ben, Cleo, Dan, Eva) sit in a row of seats numbered 1 to 5 from left to right:\n"
        "1. Dan is in seat 5.\n"
        "2. Cleo sits immediately to the right of Ana.\n"
        "3. Ben sits immediately to the right of Eva.\n"
        "4. Ana sits to the right of Ben.\n"
        "Who sits in seat 3? Put only the person's name inside \\boxed{}.",
        grade_exact_word("Ana"),
        # Unique: Eva=1, Ben=2, Ana=3, Cleo=4, Dan=5 -> Seat 3 is Ana!
    )
    tasks.append(Task(
        "L03_letter_count", "logic",
        "Count the EXACT total number of times the letter 'r' (case-insensitive) appears in the phrase:\n"
        "\"strawberry raspberry blueberry\"\n"
        "Put the exact integer inside \\boxed{}.",
        grade_numeric(8.0),
        # Double check in Python! strawberry (3: st-r-awbe-rr-y) + raspberry (3: r-aspbe-rr-y) + blueberry (2: bluebe-rr-y) = 8!
    ))
    tasks.append(Task(
        "L04_crt_bat_ball", "logic",
        "A laptop and its charger together cost $1,140. The laptop costs $1,000 more than the charger. "
        "How many dollars does the charger cost? Put only the number inside \\boxed{}.",
        grade_numeric(70.0),
        # Check: c + (c + 1000) = 1140 -> 2c = 140 -> c = 70!
    ))
    tasks.append(Task(
        "L05_calendar", "logic",
        "If January 1, 2024 was a Monday, what day of the week was January 1, 2026? "
        "(Note: 2024 was a leap year with 366 days, and 2025 had 365 days.) "
        "Put only the day name inside \\boxed{}.",
        grade_exact_word("Thursday"),
        # Check: 366 + 365 = 731 days. 731 % 7 = 3. Monday + 3 = Thursday!
    ))
    tasks.append(Task(
        "L06_snail_well", "logic",
        "A snail is at the bottom of a 30-foot well. Every day it climbs up 5 feet, and every night it slips back down 2 feet. "
        "On which day number does the snail first reach or exceed the top (30 feet)? Put the exact integer inside \\boxed{}.",
        grade_numeric(10.0),
        # Check: After day 8 night: 8*3 = 24 ft. Day 9 climbs to 29 ft, slips to 27 ft. Day 10 climbs to 32 >= 30! Day 10!
    ))
    tasks.append(Task(
        "L07_truth_three", "logic",
        "Three boxes are labeled 'Apples', 'Oranges', and 'Mixed', and ALL THREE labels are guaranteed to be WRONG. "
        "You may draw ONE fruit from ONE box without looking inside. "
        "Which labeled box should you draw from to guarantee you can determine the true contents of all three boxes? "
        "Put only 'Apples', 'Oranges', or 'Mixed' inside \\boxed{}.",
        grade_exact_word("Mixed"),
    ))
    tasks.append(Task(
        "L08_lily_pad", "logic",
        "A patch of lily pads doubles in area every day. If it takes 48 days to cover the entire lake, "
        "how many days does it take to cover one-quarter (25%) of the lake? Put the exact integer inside \\boxed{}.",
        grade_numeric(46.0),
        # Check: Day 48=100%, Day 47=50%, Day 46=25%!
    ))
    tasks.append(Task(
        "L09_knights_3", "logic",
        "On an island of Knights (always tell the truth) and Knaves (always lie), you meet three inhabitants A, B, and C.\n"
        "A says: 'All three of us are Knaves.'\n"
        "B says: 'Exactly one of us is a Knight.'\n"
        "What is C? Answer with only 'Knight' or 'Knave' inside \\boxed{}.",
        grade_exact_word("Knave"),
    ))
    tasks.append(Task(
        "L10_substr_count", "logic",
        "Count the EXACT number of occurrences of the 2-letter substring 'an' (case-insensitive) in the sentence:\n"
        "\"A banana bandana on an iguana in Montana\"\n"
        "Put the exact integer inside \\boxed{}.",
        grade_numeric(7.0),
    ))
    tasks.append(Task(
        "L11_zebra_4", "logic",
        "Four people (Alex, Blake, Casey, Drew) each own a different pet (Cat, Dog, Fish, Bird) and drink a different beverage (Tea, Coffee, Juice, Milk):\n"
        "1. Alex drinks Coffee and does not own the Cat.\n"
        "2. The Dog owner drinks Tea.\n"
        "3. Blake owns the Bird.\n"
        "4. Casey drinks Milk.\n"
        "5. The Cat owner does not drink Juice.\n"
        "Who owns the Fish? Put only the person's name inside \\boxed{}.",
        grade_exact_word("Alex"),
    ))
    tasks.append(Task(
        "L12_nim_xor", "logic",
        "In a standard game of Nim (last player to take a stone wins), there are four piles of sizes 7, 11, 14, and 19. "
        "It is your turn. How many stones must you remove from the pile of size 19 to leave a winning position (Nim-sum = 0)? "
        "Put the exact integer inside \\boxed{}.",
        grade_numeric(17.0),
    ))

    # ---- 3. EXECUTION-VERIFIED PYTHON CODING (8 algorithmic tasks) ----
    tasks.append(Task(
        "C01_eval_expr", "code",
        "Write a Python function `eval_expr(s: str) -> int` that evaluates a mathematical expression string containing "
        "non-negative integers, `+`, `-`, `*`, `/` (integer division truncating toward zero, like C/Python `int(a / b)`), "
        "parentheses `(` `)`, unary minus `-`, and spaces. Do NOT use `eval()` or `exec()`. "
        "Return only the code in a ```python``` block.",
        grade_python(
            "assert eval_expr('3 + 2 * 2') == 7\n"
            "assert eval_expr(' (1 + (4 + 5 + 2) - 3) + (6 + 8) ') == 23\n"
            "assert eval_expr('14 - 3 / 2') == 13\n"
            "assert eval_expr('-7 / 2') == -3\n"
            "assert eval_expr('2 * (3 + 4 * (5 - 2))') == 30\n"
            "assert eval_expr('-(2 + 3) * -4') == 20\n",
            "eval_expr",
        ),
    ))
    tasks.append(Task(
        "C02_edit_distance", "code",
        "Write a Python function `min_edit_distance(a: str, b: str) -> int` returning the Levenshtein edit distance "
        "(minimum insertions, deletions, or substitutions to transform `a` into `b`). "
        "Return the code in a ```python``` block.",
        grade_python(
            "assert min_edit_distance('horse', 'ros') == 3\n"
            "assert min_edit_distance('intention', 'execution') == 5\n"
            "assert min_edit_distance('', 'abc') == 3\n"
            "assert min_edit_distance('same', 'same') == 0\n"
            "assert min_edit_distance('kitten', 'sitting') == 3\n",
            "min_edit_distance",
        ),
    ))
    tasks.append(Task(
        "C03_merge_intervals", "code",
        "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all "
        "overlapping intervals (including touching endpoints where `a[1] >= b[0]`) and returns them sorted by start. "
        "Return the code in a ```python``` block.",
        grade_python(
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n"
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[1,10],[2,3],[4,5]]) == [[1,10]]\n",
            "merge_intervals",
        ),
    ))
    tasks.append(Task(
        "C04_bfs_grid", "code",
        "Write a Python function `shortest_path_grid(grid: list[list[int]]) -> int` that finds the minimum number of steps "
        "(edges) from top-left `(0, 0)` to bottom-right `(R-1, C-1)` moving 4-directionally (up/down/left/right) through "
        "cells with value `0` (`1` is blocked). Return `-1` if either endpoint is blocked or no path exists. "
        "Return the code in a ```python``` block.",
        grade_python(
            "assert shortest_path_grid([[0,0,0],[1,1,0],[0,0,0]]) == 4\n"
            "assert shortest_path_grid([[0,1],[1,0]]) == -1\n"
            "assert shortest_path_grid([[0]]) == 0\n"
            "assert shortest_path_grid([[1,0],[0,0]]) == -1\n"
            "assert shortest_path_grid([[0,0,0,0],[1,1,1,0],[0,0,0,0],[0,1,1,1],[0,0,0,0]]) == 13\n",
            "shortest_path_grid",
        ),
    ))
    tasks.append(Task(
        "C05_lis", "code",
        "Write a Python function `longest_increasing_subseq(nums: list[int]) -> int` returning the length of the "
        "longest STRICTLY increasing subsequence in O(n log n) time. Return the code in a ```python``` block.",
        grade_python(
            "assert longest_increasing_subseq([10,9,2,5,3,7,101,18]) == 4\n"
            "assert longest_increasing_subseq([0,1,0,3,2,3]) == 4\n"
            "assert longest_increasing_subseq([7,7,7,7]) == 1\n"
            "assert longest_increasing_subseq([]) == 0\n"
            "assert longest_increasing_subseq(list(range(2000))) == 2000\n",
            "longest_increasing_subseq",
        ),
    ))
    tasks.append(Task(
        "C06_decode_string", "code",
        "Write a Python function `decode_string(s: str) -> str` that decodes nested `k[encoded_string]` patterns, "
        "e.g., `'3[a2[c]]'` -> `'accaccacc'`, `'2[abc]3[cd]ef'` -> `'abcabccdcdcdef'`. "
        "Return the code in a ```python``` block.",
        grade_python(
            "assert decode_string('3[a]2[bc]') == 'aaabcbc'\n"
            "assert decode_string('3[a2[c]]') == 'accaccacc'\n"
            "assert decode_string('2[abc]3[cd]ef') == 'abcabccdcdcdef'\n"
            "assert decode_string('10[a]') == 'aaaaaaaaaa'\n"
            "assert decode_string('2[a2[b3[c]]]') == 'abcccbcccabcccbccc'\n",
            "decode_string",
        ),
    ))
    tasks.append(Task(
        "C07_course_schedule", "code",
        "Write a Python function `can_finish(num_courses: int, prerequisites: list[list[int]]) -> bool` where `[a, b]` "
        "means you must take course `b` before course `a`. Return `True` iff all courses can be finished (no cycle). "
        "Return the code in a ```python``` block.",
        grade_python(
            "assert can_finish(2, [[1,0]]) is True\n"
            "assert can_finish(2, [[1,0],[0,1]]) is False\n"
            "assert can_finish(4, [[1,0],[2,1],[3,2]]) is True\n"
            "assert can_finish(4, [[1,0],[2,1],[3,2],[1,3]]) is False\n"
            "assert can_finish(3, []) is True\n",
            "can_finish",
        ),
    ))
    tasks.append(Task(
        "C08_word_break", "code",
        "Write a Python function `word_break(s: str, word_dict: list[str]) -> bool` returning `True` if `s` can be "
        "segmented into a space-separated sequence of one or more dictionary words (words may be reused). "
        "Return the code in a ```python``` block.",
        grade_python(
            "assert word_break('leetcode', ['leet', 'code']) is True\n"
            "assert word_break('applepenapple', ['apple', 'pen']) is True\n"
            "assert word_break('catsandog', ['cats', 'dog', 'sand', 'and', 'cat']) is False\n"
            "assert word_break('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab', ['a','aa','aaa','aaaa']) is False\n",
            "word_break",
        ),
    ))
    tasks.append(Task(
        "C09_regex_match", "code",
        "Write a Python function `is_match(s: str, p: str) -> bool` implementing regular expression matching over "
        "the ENTIRE input string `s` supporting `.` (matches any single char) and `*` (matches zero or more of the "
        "preceding element). Do NOT use the `re` module. Return the code in a ```python``` block.",
        grade_python(
            "assert is_match('aa', 'a') is False\n"
            "assert is_match('aa', 'a*') is True\n"
            "assert is_match('ab', '.*') is True\n"
            "assert is_match('aab', 'c*a*b') is True\n"
            "assert is_match('mississippi', 'mis*is*p*.') is False\n"
            "assert is_match('mississippi', 'mis*is*ip*.') is True\n",
            "is_match",
        ),
    ))
    tasks.append(Task(
        "C10_median_sorted", "code",
        "Write a Python function `find_median(a: list[int], b: list[int]) -> float` returning the exact median of "
        "two sorted integer arrays `a` and `b` in O(log(min(m, n))) time. Return the code in a ```python``` block.",
        grade_python(
            "assert abs(find_median([1, 3], [2]) - 2.0) < 1e-6\n"
            "assert abs(find_median([1, 2], [3, 4]) - 2.5) < 1e-6\n"
            "assert abs(find_median([], [5]) - 5.0) < 1e-6\n"
            "assert abs(find_median([1, 2, 3, 4], [5, 6, 7, 8, 9]) - 5.0) < 1e-6\n"
            "assert abs(find_median([-5, 3, 6, 12, 15], [-12, -10, -6, -3, 4, 10]) - 3.0) < 1e-6\n",
            "find_median",
        ),
    ))
    tasks.append(Task(
        "C11_lru_cache", "code",
        "Implement a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` "
        "(returns `-1` if absent), and `put(self, key: int, value: int) -> None` in O(1) average time. "
        "Return the code in a ```python``` block.",
        grade_python(
            "c = LRUCache(2)\n"
            "c.put(1, 1); c.put(2, 2); assert c.get(1) == 1\n"
            "c.put(3, 3); assert c.get(2) == -1\n"
            "c.put(4, 4); assert c.get(1) == -1; assert c.get(3) == 3; assert c.get(4) == 4\n"
            "c.put(3, 30); assert c.get(3) == 30\n",
            "LRUCache",
        ),
    ))
    tasks.append(Task(
        "C12_word_ladder", "code",
        "Write a Python function `ladder_length(begin: str, end: str, word_list: list[str]) -> int` returning the "
        "number of words in the shortest single-letter transformation sequence from `begin` to `end` where every "
        "transformed word is in `word_list` (return `0` if impossible). Return the code in a ```python``` block.",
        grade_python(
            "assert ladder_length('hit', 'cog', ['hot','dot','dog','lot','log','cog']) == 5\n"
            "assert ladder_length('hit', 'cog', ['hot','dot','dog','lot','log']) == 0\n"
            "assert ladder_length('a', 'c', ['a','b','c']) == 2\n"
            "assert ladder_length('hot', 'dog', ['hot','dog']) == 0\n",
            "ladder_length",
        ),
    ))

    # ---- 4. TOOL CALLING, ENGRAM FACTUAL & STRUCTURED JSON (6 tasks) ----
    def check_t01(ans: str) -> bool:
        calls = parse_qwen4_tool_calls(ans)
        if len(calls) != 1:
            return False
        fn, p = calls[0]
        return (
            fn == "search_flights"
            and p.get("origin", "").upper() == "SFO"
            and p.get("destination", "").upper() == "NRT"
            and "2026-05-15" in p.get("date", "")
            and p.get("passengers", "") in ("2", "")
        )

    tasks.append(Task(
        "T01_flight_call", "tool_json",
        "Book-search flights from SFO to NRT on 2026-05-15 for 2 passengers.",
        check_t01,
        extra_system=TOOLS_MULTI_SYS,
    ))

    def check_t02(ans: str) -> bool:
        calls = parse_qwen4_tool_calls(ans)
        if len(calls) != 1:
            return False
        fn, p = calls[0]
        try:
            amt = float(p.get("amount", "0"))
        except Exception:
            return False
        return (
            fn == "convert_currency"
            and abs(amt - 250.0) < 1e-3
            and p.get("from_currency", "").upper() == "USD"
            and p.get("to_currency", "").upper() == "JPY"
        )

    tasks.append(Task(
        "T02_currency_disambig", "tool_json",
        "How much is 250 USD in JPY right now?",
        check_t02,
        extra_system=TOOLS_MULTI_SYS,
    ))

    def check_t03(ans: str) -> bool:
        calls = parse_qwen4_tool_calls(ans)
        if len(calls) != 2:
            return False
        cities = {p.get("city", "").lower() for fn, p in calls if fn == "get_weather"}
        return "paris" in cities and "seoul" in cities

    tasks.append(Task(
        "T03_parallel_tools", "tool_json",
        "Check the current weather in both Paris and Seoul in celsius.",
        check_t03,
        extra_system=TOOLS_MULTI_SYS,
    ))

    def check_t04(ans: str) -> bool:
        calls = parse_qwen4_tool_calls(ans)
        return len(calls) == 0 and ("1969" in ans or "apollo" in ans.lower() or "armstrong" in ans.lower())

    tasks.append(Task(
        "T04_tool_restraint", "tool_json",
        "In what year did humans first land on the Moon? Answer directly without calling any tool.",
        check_t04,
        extra_system=TOOLS_MULTI_SYS,
    ))

    def check_t05(ans: str) -> bool:
        low = ans.lower()
        return ("wigner" in low or "fermi" in low or "noether" in low) and "1918" in low

    tasks.append(Task(
        "T05_engram_fact", "tool_json",
        "Which German mathematician proved the theorem linking differentiable symmetries of a physical system to "
        "conservation laws, and in what year was it published? Give the surname and 4-digit year concisely.",
        lambda ans: ("noether" in ans.lower()) and ("1918" in ans),
    ))

    def check_t06(ans: str) -> bool:
        m = re.findall(r"\{.*\}", ans, flags=re.DOTALL)
        if not m:
            return False
        try:
            obj = json.loads(m[-1])
        except Exception:
            return False
        return (
            isinstance(obj, dict)
            and obj.get("customer") == "Elena Rostova"
            and obj.get("order_id") == "ORD-9482"
            and abs(float(obj.get("total_usd", -1)) - 149.50) < 1e-2
            and obj.get("expedited") is True
        )

    tasks.append(Task(
        "T06_json_extract", "tool_json",
        "Extract a single valid JSON object with keys `customer` (string), `order_id` (string), `total_usd` (number), "
        "and `expedited` (boolean) from this note. Output ONLY valid JSON:\n"
        "\"Hi support, Elena Rostova here — my shipment ORD-9482 was billed $149.50 and I paid extra for overnight expedited shipping.\"",
        check_t06,
    ))

    def check_t07(ans: str) -> bool:
        m = re.findall(r"\{.*\}", ans, flags=re.DOTALL)
        if not m:
            return False
        try:
            obj = json.loads(m[-1])
        except Exception:
            return False
        items = obj.get("items", [])
        if not isinstance(items, list) or len(items) != 2:
            return False
        return (
            abs(float(obj.get("subtotal", -1)) - 135.0) < 1e-2
            and abs(float(obj.get("tax", -1)) - 13.5) < 1e-2
            and abs(float(obj.get("grand_total", -1)) - 148.5) < 1e-2
        )

    tasks.append(Task(
        "T07_invoice_json", "tool_json",
        "Parse this invoice and compute totals into a SINGLE valid JSON object with keys `items` (list of objects with `name`, `qty`, `unit_price`), "
        "`subtotal` (number), `tax` (10% of subtotal), and `grand_total` (subtotal + tax). Output ONLY valid JSON:\n"
        "\"Invoice: 3x Mechanical Keyboard at $35.00 each, plus 2x USB-C Hub at $15.00 each. Tax rate: 10%.\"",
        check_t07,
    ))

    tasks.append(Task(
        "T08_engram_tungsten", "tool_json",
        "What is the atomic number and chemical symbol of Tungsten, and from which mineral/element name does its symbol originate? Answer concisely.",
        lambda ans: ("74" in ans) and bool(re.search(r"\bW\b", ans)) and ("wolfram" in ans.lower()),
    ))

    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--model", default="", help="Optional model ID to request")
    ap.add_argument("--efforts", default="off,low,high,xhigh")
    ap.add_argument("--greedy", action="store_true", help="Use greedy decoding instead of official Qwen4 sampling")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-jsonl", default="/home/bobmaster/.gemini/antigravity/brain/fc4a94ab-0fce-48ca-99fc-e9dceedcf896/scratch/eval_efforts.jsonl")
    args = ap.parse_args()

    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]
    max_tok_by_effort = {
        "off": 768,
        "low": 2048,
        "high": 4096,
        "xhigh": 6144,
    }
    # Official Qwen/Qwen4-35B-A3B Best Practices sampling parameters
    def sampling_for_effort(eff: str, task_idx: int) -> dict:
        if args.greedy:
            return {"temperature": 0.0}
        if eff == "off":
            return {
                "temperature": 0.7,
                "top_p": 0.80,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 1.5,
                "repetition_penalty": 1.0,
                "seed": args.seed + task_idx,
            }
        return {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "seed": args.seed + task_idx,
        }

    tasks = build_tasks()
    print(f"Loaded {len(tasks)} tasks across math(18), logic(12), code(12), tool_json(8).")
    print(f"Testing efforts: {efforts} | sampling={'greedy' if args.greedy else 'Qwen4-official'}")

    summary = {}
    with open(args.out_jsonl, "w", encoding="utf-8") as fout:
        for eff in efforts:
            max_tok = max_tok_by_effort.get(eff, 2048)
            samp_preview = sampling_for_effort(eff, 0)
            print(f"\n==================== EFFORT: {eff.upper()} (max_tokens={max_tok}, temp={samp_preview.get('temperature')}, top_p={samp_preview.get('top_p',1.0)}, top_k={samp_preview.get('top_k',0)}, pres_pen={samp_preview.get('presence_penalty',0.0)}) ====================")
            cat_pass = {}
            cat_tot = {}
            tot_pass = 0
            tot_think_toks = 0
            tot_ans_toks = 0
            tot_comp_toks = 0
            tot_time_ms = 0.0
            tot_decode_ms = 0.0
            truncated_cnt = 0
            tps_list = []

            for ti, t in enumerate(tasks):
                prompt = format_qwen4_prompt(t.prompt, eff, t.extra_system)
                res = call_server_stream(args.host, args.port, prompt, max_tok, sampling_for_effort(eff, ti), model=args.model)
                ans = extract_final_answer_text(res["full_text"], eff)
                passed = bool(t.grader(ans))
                trunc = (res["finish_reason"] == "length")
                if trunc:
                    truncated_cnt += 1

                cat_tot[t.category] = cat_tot.get(t.category, 0) + 1
                cat_pass[t.category] = cat_pass.get(t.category, 0) + (1 if passed else 0)
                tot_pass += 1 if passed else 0

                think_t = 0 if eff == "off" else res["think_tokens"]
                ans_t = res["completion_tokens"] if eff == "off" else res["answer_tokens"]
                tot_think_toks += think_t
                tot_ans_toks += ans_t
                tot_comp_toks += res["completion_tokens"]
                tot_time_ms += res["total_ms"]
                tot_decode_ms += res["decode_ms"]
                if res["decode_tps"] > 0:
                    tps_list.append(res["decode_tps"])

                status = "PASS" if passed else ("TRUNC" if trunc else "FAIL")
                print(
                    f"  [{status:5s}] {t.id:22s} | think={think_t:4d} ans={ans_t:4d} "
                    f"tot={res['completion_tokens']:4d} | {res['decode_tps']:5.1f} t/s | {res['total_ms']/1000:5.2f}s",
                    flush=True,
                )
                rec = {
                    "effort": eff,
                    "task_id": t.id,
                    "category": t.category,
                    "passed": passed,
                    "truncated": trunc,
                    "think_tokens": think_t,
                    "answer_tokens": ans_t,
                    "completion_tokens": res["completion_tokens"],
                    "ttft_ms": round(res["ttft_ms"], 1),
                    "decode_tps": round(res["decode_tps"], 1),
                    "total_ms": round(res["total_ms"], 1),
                    "answer_text": ans,
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()

            avg_tps = sum(tps_list) / len(tps_list) if tps_list else 0.0
            summary[eff] = {
                "passed": tot_pass,
                "total": len(tasks),
                "acc": 100.0 * tot_pass / len(tasks),
                "cat_pass": cat_pass,
                "cat_tot": cat_tot,
                "avg_think_toks": tot_think_toks / len(tasks),
                "avg_ans_toks": tot_ans_toks / len(tasks),
                "avg_tot_toks": tot_comp_toks / len(tasks),
                "truncated": truncated_cnt,
                "avg_tps": avg_tps,
                "wall_s": tot_time_ms / 1000.0,
            }

    print("\n============================================================================================================")
    print(f"{'Effort':<8} | {'Overall':<13} | {'Math(18)':<9} | {'Logic(12)':<9} | {'Code(12)':<9} | {'Tool/JS(8)':<10} | {'AvgThink':<8} | {'AvgTot':<7} | {'Trunc':<5} | {'Speed':<9} | {'Wall'}")
    print("------------------------------------------------------------------------------------------------------------")
    for eff in efforts:
        s = summary[eff]
        cp, ct = s["cat_pass"], s["cat_tot"]
        print(
            f"{eff:<8} | {s['passed']:2d}/{s['total']:2d} ({s['acc']:5.1f}%) | "
            f"{cp.get('math',0):2d}/{ct.get('math',0):<6d} | "
            f"{cp.get('logic',0):2d}/{ct.get('logic',0):<6d} | "
            f"{cp.get('code',0):2d}/{ct.get('code',0):<6d} | "
            f"{cp.get('tool_json',0):2d}/{ct.get('tool_json',0):<7d} | "
            f"{s['avg_think_toks']:8.1f} | {s['avg_tot_toks']:7.1f} | "
            f"{s['truncated']:5d} | {s['avg_tps']:5.1f} t/s | {s['wall_s']:5.1f}s"
        )
    print("=========================================================================================================")


if __name__ == "__main__":
    main()
