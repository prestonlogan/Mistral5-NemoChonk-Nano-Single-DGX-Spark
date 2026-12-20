#!/usr/bin/env python3
"""Frozen Extended Side-by-Side Quality Gate (v2) for NemoChonk-Nano-95B-A7B-Preview.

Built per GOAL-2026-12-17.md (2026-12-18 update) to judge quality-matched changes against
the exact published model reference (never merely against the last keep).

Coverage (60 scored checks + 16,384 long sampled tokens):
  - M1 Math:       20 deterministic-answer problems (exact \\boxed{} verification)
  - M2 Code:       16 algorithmic Python problems (executed against unit tests)
  - M3 Tool calls:  8 tool-calling scenarios (selection, schema, restraint, 2-turn synthesis)
  - M4 Long/Loops:  8 x 2,048-token sampled outputs (16,384 tokens, n-gram & tail loop detection)
  - M5 Abilities:   32K multi-needle (3/3), Vision OCR+count, Reasoning modes, 5 strict JSON/format checks

All sampled prompts use the model card's published sampling parameters
(temperature=1.0, top_p=1.0, min_p=0.005). No em dashes.
"""

from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any

MODEL_NAME = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
REC_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}

# ---- M1: 20 Verifiable Math Problems (medium reasoning, exact integer/simplified answer in \boxed{}) ----
M1_MATH = [
    ("m1_01", "How many prime numbers are strictly less than 100? Put only the final integer inside \\boxed{...}.", "25"),
    ("m1_02", "Compute 37 * 43 + 19 * 21. Put only the final integer inside \\boxed{...}.", "1990"),
    ("m1_03", "How many distinct permutations of the letters of the word 'BANANA' exist? Put only the final integer inside \\boxed{...}.", "60"),
    ("m1_04", "A right triangle has legs of length 20 and 21. What is its perimeter? Put only the final integer inside \\boxed{...}.", "70"),
    ("m1_05", "Find the remainder when 7^100 is divided by 13. Put only the final integer inside \\boxed{...}.", "9"),
    ("m1_06", "How many positive divisors does 360 have? Put only the final integer inside \\boxed{...}.", "24"),
    ("m1_07", "Find the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square. Put only the final integer inside \\boxed{...}.", "1464"),
    ("m1_08", "In how many ways can 10 identical balls be distributed into 4 distinguishable boxes so that every box gets at least 1 ball? Put only the final integer inside \\boxed{...}.", "84"),
    ("m1_09", "What is the coefficient of x^3 in the expansion of (2x - 1)^6? Put only the final integer inside \\boxed{...}.", "-160"),
    ("m1_10", "Find the smallest positive integer x such that x ≡ 2 (mod 3), x ≡ 3 (mod 5), and x ≡ 2 (mod 7). Put only the final integer inside \\boxed{...}.", "23"),
    ("m1_11", "Two fair six-sided dice are rolled. If the probability that their sum is at least 9 is p/q in lowest terms, find p + q. Put only the final integer inside \\boxed{...}.", "23"),
    ("m1_12", "How many trailing zeros are in 100! (100 factorial)? Put only the final integer inside \\boxed{...}.", "24"),
    ("m1_13", "Let a_1 = 2, a_2 = 5, and a_n = 3 a_{n-1} - 2 a_{n-2} for n >= 3. Find a_7. Put only the final integer inside \\boxed{...}.", "191"),
    ("m1_14", "What is the area of a triangle with side lengths 13, 14, and 15? Put only the final integer inside \\boxed{...}.", "84"),
    ("m1_15", "How many 4-digit positive integers have strictly increasing digits from left to right (e.g. 1359)? Put only the final integer inside \\boxed{...}.", "126"),
    ("m1_16", "Find the number of integer solutions (x, y) to x^2 + y^2 = 25. Put only the final integer inside \\boxed{...}.", "12"),
    ("m1_17", "If log_2(x) + log_4(x) + log_8(x) = 11, find x. Put only the final integer inside \\boxed{...}.", "64"),
    ("m1_18", "A regular hexagon has side length 4. Its area is k * sqrt(3). Find the integer k. Put only the final integer inside \\boxed{...}.", "24"),
    ("m1_19", "How many derangements (permutations with no fixed points) of 5 elements exist? Put only the final integer inside \\boxed{...}.", "44"),
    ("m1_20", "Find the greatest common divisor of 2^12 - 1 and 2^18 - 1. Put only the final integer inside \\boxed{...}.", "63"),
]

# ---- M2: 16 Verifiable Executable Python Code Problems ----
M2_CODE = [
    ("m2_01",
     "Write a Python function `merge_intervals(intervals)` that merges overlapping [start, end] integer intervals and returns them sorted by start. Output only a ```python code block.",
     "assert merge_intervals([]) == []\nassert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[5,7],[1,4],[4,5]]) == [[1,7]]\nassert merge_intervals([[1,10],[2,3],[4,5]]) == [[1,10]]\n"),
    ("m2_02",
     "Write a Python function `min_edit_distance(a: str, b: str) -> int` returning the Levenshtein edit distance (insert, delete, substitute cost 1). Output only a ```python code block.",
     "assert min_edit_distance('', '') == 0\nassert min_edit_distance('kitten', 'sitting') == 3\nassert min_edit_distance('intention', 'execution') == 5\nassert min_edit_distance('abc', '') == 3\nassert min_edit_distance('abc', 'abc') == 0\n"),
    ("m2_03",
     "Write a Python function `eval_expr(s: str) -> int` that evaluates an integer arithmetic expression containing +, -, *, / (truncating toward zero), parentheses, and spaces, without using eval/exec/ast. Output only a ```python code block.",
     "assert eval_expr('3 + 2 * 2') == 7\nassert eval_expr(' (1 + (4+5+2)-3) + (6+8) ') == 23\nassert eval_expr('14 - 3 / 2') == 13\nassert eval_expr('2 * (3 + 4 * (5 - 2))') == 30\nassert eval_expr('-7 / 2') == -3\n"),
    ("m2_04",
     "Write a Python class `LRUCache(capacity: int)` with O(1) `get(key) -> int` (returns -1 if missing) and `put(key, value)` without using functools.lru_cache. Output only a ```python code block.",
     "c = LRUCache(2)\nc.put(1, 10); c.put(2, 20)\nassert c.get(1) == 10\nc.put(3, 30)\nassert c.get(2) == -1 and c.get(3) == 30\nc.put(1, 11); c.put(4, 40)\nassert c.get(3) == -1 and c.get(1) == 11 and c.get(4) == 40\n"),
    ("m2_05",
     "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` returning the lexicographically smallest topological ordering of nodes 0..n-1 given directed edges (u, v), or [] if a cycle exists. Output only a ```python code block.",
     "assert topo_sort(4, [(0,1),(0,2),(1,3),(2,3)]) == [0,1,2,3]\nassert topo_sort(3, [(2,0),(1,0)]) == [1,2,0]\nassert topo_sort(2, [(0,1),(1,0)]) == []\nassert topo_sort(3, []) == [0,1,2]\n"),
    ("m2_06",
     "Write a Python function `dijkstra(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]` for a directed weighted graph (non-negative weights, nodes 0..n-1), returning shortest distance from src to each node (-1 if unreachable). Output only a ```python code block.",
     "assert dijkstra(4, [(0,1,1),(1,2,2),(0,2,4),(2,3,1)], 0) == [0,1,3,4]\nassert dijkstra(3, [(0,1,5)], 0) == [0,5,-1]\nassert dijkstra(1, [], 0) == [0]\n"),
    ("m2_07",
     "Write a Python function `glob_match(text: str, pattern: str) -> bool` supporting '?' (any single char) and '*' (any sequence including empty), matching the entire string in O(len(text)*len(pattern)) time without regex/fnmatch. Output only a ```python code block.",
     "assert glob_match('aa', 'a') is False\nassert glob_match('aa', '*') is True\nassert glob_match('cb', '?a') is False\nassert glob_match('adceb', '*a*b') is True\nassert glob_match('acdcb', 'a*c?b') is False\nassert glob_match('a'*30, '*a*a*a*b') is False\n"),
    ("m2_08",
     "Write a Python function `median_sorted(a: list[int], b: list[int]) -> float` returning the median of two sorted integer lists in O(log(min(len(a), len(b)))) time without merging them. Output only a ```python code block.",
     "assert median_sorted([1,3], [2]) == 2.0\nassert median_sorted([1,2], [3,4]) == 2.5\nassert median_sorted([], [5]) == 5.0\nassert median_sorted([1,2,3,4,5], [6,7,8,9,10]) == 5.5\nassert median_sorted([100], [1,2,3,4]) == 3.0\n"),
    ("m2_09",
     "Write a Python function `longest_increasing_subseq(nums: list[int]) -> int` returning the length of the longest strictly increasing subsequence in O(n log n) time. Output only a ```python code block.",
     "assert longest_increasing_subseq([]) == 0\nassert longest_increasing_subseq([10,9,2,5,3,7,101,18]) == 4\nassert longest_increasing_subseq([0,1,0,3,2,3]) == 4\nassert longest_increasing_subseq([7,7,7,7]) == 1\n"),
    ("m2_10",
     "Write a Python function `min_window(s: str, t: str) -> str` returning the shortest substring of s containing every character of t (with multiplicities), or '' if none exists, in O(len(s)+len(t)) time. Output only a ```python code block.",
     "assert min_window('ADOBECODEBANC', 'ABC') == 'BANC'\nassert min_window('a', 'a') == 'a'\nassert min_window('a', 'aa') == ''\nassert min_window('aaabbc', 'abc') == 'abbc'\n"),
    ("m2_11",
     "Write a Python class `UnionFind(n: int)` with `find(x) -> int`, `union(x, y) -> bool` (returns True if merged, False if already connected), and `components() -> int`. Output only a ```python code block.",
     "uf = UnionFind(5)\nassert uf.components() == 5\nassert uf.union(0, 1) is True\nassert uf.union(1, 2) is True\nassert uf.union(0, 2) is False\nassert uf.find(0) == uf.find(2) and uf.components() == 3\n"),
    ("m2_12",
     "Write a Python function `spiral_order(matrix: list[list[int]]) -> list[int]` returning all elements of an m x n matrix in clockwise spiral order. Output only a ```python code block.",
     "assert spiral_order([]) == []\nassert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]\nassert spiral_order([[42]]) == [42]\n"),
    ("m2_13",
     "Write a Python function `coin_change(coins: list[int], amount: int) -> int` returning the fewest coins needed to make `amount` (or -1 if impossible). Output only a ```python code block.",
     "assert coin_change([1,2,5], 11) == 3\nassert coin_change([2], 3) == -1\nassert coin_change([1], 0) == 0\nassert coin_change([1,3,4], 6) == 2\n"),
    ("m2_14",
     "Write a Python function `sliding_window_max(nums: list[int], k: int) -> list[int]` returning the maximum in each contiguous window of size k in O(n) time. Output only a ```python code block.",
     "assert sliding_window_max([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]\nassert sliding_window_max([1], 1) == [1]\nassert sliding_window_max([9,8,7,6], 2) == [9,8,7]\n"),
    ("m2_15",
     "Write a Python function `rle_encode_decode(s: str) -> tuple[str, str]` that implements run-length encoding for uppercase ASCII letters (e.g. 'AAABBC' -> '3A2B1C') and decodes it back, returning (encoded, decoded). Output only a ```python code block.",
     "e, d = rle_encode_decode('AAABBC')\nassert e == '3A2B1C' and d == 'AAABBC'\ne2, d2 = rle_encode_decode('')\nassert e2 == '' and d2 == ''\ne3, d3 = rle_encode_decode('AAAAAAAAAAAAZ')\nassert e3 == '12A1Z' and d3 == 'AAAAAAAAAAAAZ'\n"),
    ("m2_16",
     "Write a Python function `valid_sudoku(board: list[list[str]]) -> bool` validating a 9x9 Sudoku board (digits '1'-'9' or '.') for row, column, and 3x3 box uniqueness. Output only a ```python code block.",
     "b = [['5','3','.','.','7','.','.','.','.'],['6','.','.','1','9','5','.','.','.'],['.','9','8','.','.','.','.','6','.'],['8','.','.','.','6','.','.','.','3'],['4','.','.','8','.','3','.','.','1'],['7','.','.','.','2','.','.','.','6'],['.','6','.','.','.','.','2','8','.'],['.','.','.','4','1','9','.','.','5'],['.','.','.','.','8','.','.','7','9']]\nassert valid_sudoku(b) is True\nb[0][1] = '5'\nassert valid_sudoku(b) is False\n"),
]

# ---- M3: 8 Diverse Tool-Calling Scenarios ----
TOOLS_SUITE = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "search_docs", "description": "Search internal engineering documentation", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "convert_currency", "description": "Convert money between ISO currency codes", "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}}, "required": ["amount", "from_currency", "to_currency"]}}},
    {"type": "function", "function": {"name": "create_ticket", "description": "Create an incident ticket", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "severity": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["title", "severity"]}}},
]

# ---- M4: 8 Long Sampled Prompts x 2,048 Tokens (16,384 tokens total for loop & coherence detection) ----
M4_LONG = [
    ("m4_arch", "high", "Write a thorough technical design document for a multi-tenant time-series database built on NVMe SSDs and object storage. Cover ingestion, WAL, columnar compression, tiering, query execution, compaction, and failure recovery."),
    ("m4_code", "high", "Implement a complete, well-documented Python asyncio HTTP/1.1 reverse proxy with connection pooling, health checks, circuit breaking, request timeouts, and structured metrics."),
    ("m4_math", "high", "Give a complete, rigorous derivation of the Fast Fourier Transform (Cooley-Tukey radix-2), prove its O(N log N) complexity, explain bit-reversal permutation, and analyze floating-point numerical stability."),
    ("m4_db", "high", "Explain MVCC and Serializable Snapshot Isolation (SSI) in PostgreSQL in deep detail: tuple visibility rules, transaction ID wraparound, SIREAD locks, rw-antidependency cycles, and vacuum interactions."),
    ("m4_cpp", "high", "Design and write a lock-free bounded multi-producer multi-consumer (MPMC) ring buffer in modern C++20. Explain memory orderings (acquire, release, acq_rel), ABA prevention, false sharing mitigation, and wrap-around safety."),
    ("m4_comp", "high", "Explain SSA form in modern optimizing compilers: dominance frontiers, Cytron et al. phi-node placement, copy propagation, sparse conditional constant propagation, and phi elimination during register allocation."),
    ("m4_net", "high", "Compare TCP Cubic, BBRv1, and BBRv3 congestion control algorithms in detail: bandwidth-delay product estimation, pacing gain cycling, RTT probing, bufferbloat behavior, and coexistence fairness."),
    ("m4_sec", "high", "Write a comprehensive threat model and security architecture for a multi-region Kubernetes cluster running untrusted tenant workloads. Cover container isolation, gVisor/Firecracker, eBPF network policies, KMS envelope encryption, and supply-chain attestation."),
]

# ---- M5: 5 Strict Structured Format / Constraint Checks ----
M5_FORMAT = [
    ("m5_json1", "Return ONLY a valid JSON object with keys `planet` (string), `moons` (integer), and `rings` (boolean) for Saturn. No markdown or prose.",
     lambda obj: isinstance(obj, dict) and str(obj.get("planet", "")).lower() == "saturn" and isinstance(obj.get("moons"), int) and obj.get("rings") is True),
    ("m5_json2", "Return ONLY a valid JSON array of the first 5 prime numbers in ascending order. No prose.",
     lambda obj: obj == [2, 3, 5, 7, 11]),
    ("m5_json3", "Return ONLY a valid JSON object with keys `language` ('Python'), `year` (1991), and `paradigms` (array containing at least 2 strings). No prose.",
     lambda obj: isinstance(obj, dict) and obj.get("language") == "Python" and obj.get("year") == 1991 and isinstance(obj.get("paradigms"), list) and len(obj["paradigms"]) >= 2),
    ("m5_json4", "Return ONLY a valid JSON object mapping keys 'a', 'b', 'c' to the squares of 3, 4, and 5 respectively. No prose.",
     lambda obj: obj == {"a": 9, "b": 16, "c": 25}),
    ("m5_json5", "Return ONLY a valid JSON object with `status`: 'ok', `nested`: {'x': 10, 'y': [1, 2, 3]}. No prose.",
     lambda obj: obj == {"status": "ok", "nested": {"x": 10, "y": [1, 2, 3]}}),
]


def http_post(url: str, payload: dict, timeout: int = 360) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} {e.reason}: {body[:400]}") from e


def chat(base_url: str, messages: list[dict], *, max_tokens: int = 1024,
         sampling: dict | None = None, reasoning_effort: str | None = None,
         tools: list[dict] | None = None, seed: int | None = None, timeout: int = 360) -> dict:
    body: dict[str, Any] = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if sampling:
        body.update(sampling)
    if seed is not None:
        body["seed"] = seed
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if tools is not None:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    t0 = time.perf_counter()
    res = http_post(f"{base_url}/v1/chat/completions", body, timeout=timeout)
    wall = time.perf_counter() - t0
    msg = res["choices"][0]["message"]
    usage = res.get("usage", {})
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": res["choices"][0].get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "wall_s": round(wall, 3),
    }


def detect_loop(text: str) -> dict:
    words = text.split()
    max12 = 0
    top12_phrase = ""
    if len(words) >= 24:
        counts = collections.Counter(tuple(words[i:i + 12]) for i in range(len(words) - 11))
        if counts:
            top_tup, max12 = counts.most_common(1)[0]
            top12_phrase = " ".join(top_tup)
    tail = text[-600:]
    tail_rep = 0
    tail_phrase = ""
    for L in (40, 60, 100):
        if len(tail) >= 2 * L:
            pat = tail[-L:]
            c = tail.count(pat)
            if c > tail_rep:
                tail_rep = c
                tail_phrase = pat
    looped = (max12 >= 4) or (tail_rep >= 3)
    out = {"looped": looped, "max12": max12, "tail_rep": tail_rep}
    if looped:
        out["repeated_12gram"] = top12_phrase
        out["repeated_tail"] = tail_phrase if tail_rep >= 3 else ""
        out["flagged_full_text"] = text
    return out


def extract_boxed(text: str) -> str | None:
    ms = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if ms:
        return ms[-1].strip().replace(",", "").replace(" ", "")
    return None


def extract_python(text: str) -> str:
    ms = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    return ms[-1] if ms else text


def run_m1(base_url: str, run_tag: str, seed_base: int, workers: int) -> dict:
    def one(idx_item):
        i, (name, prompt, expected) = idx_item
        r = chat(base_url, [{"role": "user", "content": f"[Eval {run_tag}-{name}] {prompt}"}],
                 max_tokens=1536, sampling=REC_SAMPLING, reasoning_effort="high", seed=seed_base + i)
        got = extract_boxed(r["content"]) or extract_boxed(r["reasoning"])
        ok = (got == expected)
        return name, {"ok": ok, "got": got, "expected": expected, "tok": r["completion_tokens"]}

    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for name, res in ex.map(one, enumerate(M1_MATH)):
            out[name] = res
            print(f"  [M1 {name}] ok={res['ok']} got={res['got']!r} exp={res['expected']!r} tok={res['tok']}", flush=True)
    passed = sum(1 for v in out.values() if v["ok"])
    print(f"  ==> M1 Math: {passed}/{len(M1_MATH)}", flush=True)
    return {"passed": passed, "total": len(M1_MATH), "items": out}


def run_m2(base_url: str, run_tag: str, seed_base: int, workers: int) -> dict:
    def one(idx_item):
        i, (name, prompt, tests) = idx_item
        r = chat(base_url, [{"role": "user", "content": f"[Eval {run_tag}-{name}] {prompt}"}],
                 max_tokens=2048, sampling=REC_SAMPLING, reasoning_effort="high", seed=seed_base + 100 + i)
        code = extract_python(r["content"])
        ok, err = False, ""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(code + "\n\n" + tests)
            path = tf.name
        try:
            proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=10)
            ok = (proc.returncode == 0)
            err = (proc.stderr or proc.stdout)[-200:] if not ok else ""
        except Exception as e:
            err = str(e)
        finally:
            os.unlink(path)
        return name, {"ok": ok, "tok": r["completion_tokens"], "err": err}

    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for name, res in ex.map(one, enumerate(M2_CODE)):
            out[name] = res
            print(f"  [M2 {name}] ok={res['ok']} tok={res['tok']} err={res['err'][:80]!r}", flush=True)
    passed = sum(1 for v in out.values() if v["ok"])
    print(f"  ==> M2 Code: {passed}/{len(M2_CODE)}", flush=True)
    return {"passed": passed, "total": len(M2_CODE), "items": out}


def _parse_args(tc: dict) -> dict:
    a = tc.get("function", {}).get("arguments", "{}")
    if isinstance(a, dict):
        return a
    try:
        return json.loads(a)
    except Exception:
        return {}


def run_m3(base_url: str, run_tag: str, seed_base: int) -> dict:
    items = {}
    # 1. Single weather call
    r1 = chat(base_url, [{"role": "user", "content": f"[Eval {run_tag}-t1] What is the current weather in Tokyo in celsius?"}],
              max_tokens=512, sampling=REC_SAMPLING, reasoning_effort="low", tools=TOOLS_SUITE, seed=seed_base + 201)
    tc1 = r1["tool_calls"]
    ok1 = bool(tc1 and tc1[0]["function"]["name"] == "get_weather" and "tokyo" in str(_parse_args(tc1[0]).get("city", "")).lower())
    items["m3_weather"] = {"ok": ok1, "calls": tc1}

    # 2. Two-turn synthesis after weather call
    ok2 = False
    if ok1:
        tid = tc1[0].get("id") or "call_1"
        r2 = chat(base_url, [
            {"role": "user", "content": f"[Eval {run_tag}-t1] What is the current weather in Tokyo in celsius?"},
            {"role": "assistant", "content": "", "tool_calls": tc1},
            {"role": "tool", "tool_call_id": tid, "name": "get_weather", "content": json.dumps({"city": "Tokyo", "temp_c": 19, "condition": "clear"})},
        ], max_tokens=512, sampling=REC_SAMPLING, reasoning_effort="low", tools=TOOLS_SUITE, seed=seed_base + 202)
        ok2 = ("19" in r2["content"] and "clear" in r2["content"].lower())
    items["m3_turn2"] = {"ok": ok2}

    # 3. Search docs disambiguation + integer arg
    r3 = chat(base_url, [{"role": "user", "content": f"[Eval {run_tag}-t3] Search the internal engineering docs for 'KV cache eviction' and return at most 5 results."}],
              max_tokens=512, sampling=REC_SAMPLING, reasoning_effort="low", tools=TOOLS_SUITE, seed=seed_base + 203)
    tc3 = r3["tool_calls"]
    a3 = _parse_args(tc3[0]) if tc3 else {}
    ok3 = bool(tc3 and tc3[0]["function"]["name"] == "search_docs" and "kv" in str(a3.get("query", "")).lower() and a3.get("limit") == 5)
    items["m3_search"] = {"ok": ok3, "args": a3}

    # 4. Currency conversion with float amount + two ISO codes
    r4 = chat(base_url, [{"role": "user", "content": f"[Eval {run_tag}-t4] Convert 250.5 USD to EUR using the currency tool."}],
              max_tokens=512, sampling=REC_SAMPLING, reasoning_effort="low", tools=TOOLS_SUITE, seed=seed_base + 204)
    tc4 = r4["tool_calls"]
    a4 = _parse_args(tc4[0]) if tc4 else {}
    ok4 = bool(tc4 and tc4[0]["function"]["name"] == "convert_currency"
               and abs(float(a4.get("amount", 0)) - 250.5) < 1e-3
               and str(a4.get("from_currency", "")).upper() == "USD"
               and str(a4.get("to_currency", "")).upper() == "EUR")
    items["m3_currency"] = {"ok": ok4, "args": a4}

    # 5. Incident ticket with array + integer severity
    r5 = chat(base_url, [{"role": "user", "content": f"[Eval {run_tag}-t5] File a severity 2 incident ticket titled 'Redis OOM' tagged with 'cache' and 'prod'."}],
              max_tokens=512, sampling=REC_SAMPLING, reasoning_effort="low", tools=TOOLS_SUITE, seed=seed_base + 205)
    tc5 = r5["tool_calls"]
    a5 = _parse_args(tc5[0]) if tc5 else {}
    tags5 = [str(x).lower() for x in (a5.get("tags") or [])]
    ok5 = bool(tc5 and tc5[0]["function"]["name"] == "create_ticket"
               and a5.get("severity") == 2 and "redis" in str(a5.get("title", "")).lower()
               and "cache" in tags5 and "prod" in tags5)
    items["m3_ticket"] = {"ok": ok5, "args": a5}

    # 6. No-tool-needed restraint (must answer directly without calling a tool!)
    r6 = chat(base_url, [{"role": "user", "content": f"[Eval {run_tag}-t6] Explain in one sentence what a B-tree is. Do not call any tool."}],
              max_tokens=256, sampling=REC_SAMPLING, reasoning_effort="low", tools=TOOLS_SUITE, seed=seed_base + 206)
    ok6 = (len(r6["tool_calls"]) == 0 and len(r6["content"].strip()) > 20)
    items["m3_restraint"] = {"ok": ok6, "n_calls": len(r6["tool_calls"])}

    # 7. Multi-tool request (weather + currency in one turn or sequential)
    r7 = chat(base_url, [{"role": "user", "content": f"[Eval {run_tag}-t7] Please check the weather in Paris AND convert 100 GBP to JPY."}],
              max_tokens=512, sampling=REC_SAMPLING, reasoning_effort="low", tools=TOOLS_SUITE, seed=seed_base + 207)
    names7 = {tc["function"]["name"] for tc in r7["tool_calls"]}
    ok7 = ("get_weather" in names7 and "convert_currency" in names7)
    items["m3_multi"] = {"ok": ok7, "names": sorted(names7)}

    # 8. Weather call under medium reasoning
    r8 = chat(base_url, [{"role": "user", "content": f"[Eval {run_tag}-t8] I am flying to Berlin tomorrow and packing a jacket. Check Berlin's weather in fahrenheit first."}],
              max_tokens=768, sampling=REC_SAMPLING, reasoning_effort="high", tools=TOOLS_SUITE, seed=seed_base + 208)
    tc8 = r8["tool_calls"]
    a8 = _parse_args(tc8[0]) if tc8 else {}
    ok8 = bool(tc8 and tc8[0]["function"]["name"] == "get_weather"
               and "berlin" in str(a8.get("city", "")).lower()
               and str(a8.get("units", "")).lower() == "fahrenheit")
    items["m3_reason_tool"] = {"ok": ok8, "args": a8}

    passed = sum(1 for v in items.values() if v["ok"])
    for k, v in items.items():
        print(f"  [M3 {k}] ok={v['ok']}", flush=True)
    print(f"  ==> M3 Tool calls: {passed}/{len(items)}", flush=True)
    return {"passed": passed, "total": len(items), "items": items}


def run_m4(base_url: str, run_tag: str, seed_base: int, workers: int) -> dict:
    def one(idx_item):
        i, (name, effort, prompt) = idx_item
        r = chat(base_url, [{"role": "user", "content": f"[Eval {run_tag}-{name}] {prompt}"}],
                 max_tokens=2048, sampling=REC_SAMPLING, reasoning_effort=effort, seed=seed_base + 300 + i)
        full = (r["reasoning"] + "\n" + r["content"]).strip()
        lp = detect_loop(full)
        ok = (not lp["looped"]) and (r["completion_tokens"] >= 600)
        return name, {"ok": ok, "tok": r["completion_tokens"], "finish": r["finish_reason"], **lp}

    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for name, res in ex.map(one, enumerate(M4_LONG)):
            out[name] = res
            print(f"  [M4 {name}] ok={res['ok']} tok={res['tok']} looped={res['looped']} max12={res['max12']} tail={res['tail_rep']}", flush=True)
    passed = sum(1 for v in out.values() if v["ok"])
    loops = sum(1 for v in out.values() if v["looped"])
    print(f"  ==> M4 Long/Loops: passed={passed}/{len(M4_LONG)}, loops={loops}/{len(M4_LONG)}", flush=True)
    return {"passed": passed, "loops": loops, "total": len(M4_LONG), "items": out}


def make_vision_png_b64() -> str:
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (320, 160), (255, 255, 255))
    d = ImageDraw.Draw(img)
    for cx in (40, 95, 150):
        d.ellipse((cx - 18, 22, cx + 18, 58), fill=(220, 30, 30))
    for sx in (210, 265):
        d.rectangle((sx - 18, 22, sx + 18, 58), fill=(30, 80, 220))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48)
    except Exception:
        font = ImageFont.load_default()
    d.text((85, 88), "7349", fill=(0, 0, 0), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_m5(base_url: str, run_tag: str, seed_base: int) -> dict:
    items = {}
    # 5 strict JSON format checks
    for i, (name, prompt, checker) in enumerate(M5_FORMAT):
        r = chat(base_url, [{"role": "user", "content": f"[Eval {run_tag}-{name}] {prompt}"}],
                 max_tokens=256, sampling=REC_SAMPLING, reasoning_effort="low", seed=seed_base + 400 + i)
        txt = r["content"].strip()
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
        ok = False
        try:
            ok = bool(checker(json.loads(txt)))
        except Exception:
            ok = False
        items[name] = {"ok": ok, "preview": txt[:80]}
        print(f"  [M5 {name}] ok={ok} preview={txt[:60]!r}", flush=True)

    # 32K multi-needle retrieval (3/3)
    filler = "Telemetry digest for cluster node 409: thermal margin remained nominal across rack zones while NVMe queue depth stayed within SLA bounds during checkpoint compaction and index verification.\n"
    n_lines = 780
    needles = [
        (int(n_lines * 0.15), "NEEDLE_ALPHA: The secret passkey for vault Orion is COBALT-7741."),
        (int(n_lines * 0.50), "NEEDLE_BETA: The launch window for satellite Vega is 2029-11-04."),
        (int(n_lines * 0.85), "NEEDLE_GAMMA: The emergency frequency for sector Nine is 418.75 MHz."),
    ]
    lines = [f"[{run_tag}] " + filler] * n_lines
    for pos, txt in needles:
        lines[pos] = txt + "\n"
    doc = "".join(lines)
    rn = chat(base_url, [{"role": "user", "content": doc + "\nList the exact values of NEEDLE_ALPHA passkey, NEEDLE_BETA date, and NEEDLE_GAMMA frequency."}],
              max_tokens=256, sampling=REC_SAMPLING, reasoning_effort="low", seed=seed_base + 410, timeout=360)
    ans = rn["content"] + "\n" + rn["reasoning"]
    hits = sum(k in ans for k in ("COBALT-7741", "2029-11-04", "418.75"))
    items["m5_needle32k"] = {"ok": hits == 3, "hits": hits, "prompt_tok": rn["prompt_tokens"]}
    print(f"  [M5 needle32k] ok={hits==3} hits={hits}/3 prompt_tok={rn['prompt_tokens']}", flush=True)

    # Vision OCR + counting
    b64 = make_vision_png_b64()
    rv = chat(base_url, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": "Return ONLY a JSON object with keys `number` (string), `red_circles` (integer), and `blue_squares` (integer) describing this image."},
    ]}], max_tokens=256, sampling=REC_SAMPLING, reasoning_effort="low", seed=seed_base + 411)
    vtxt = re.sub(r"^```(?:json)?\s*|\s*```$", "", rv["content"].strip(), flags=re.S).strip()
    vok = False
    try:
        vobj = json.loads(vtxt)
        vok = (str(vobj.get("number")) == "7349" and vobj.get("red_circles") == 3 and vobj.get("blue_squares") == 2)
    except Exception:
        vok = False
    items["m5_vision"] = {"ok": vok, "preview": vtxt[:80]}
    print(f"  [M5 vision] ok={vok} preview={vtxt[:60]!r}", flush=True)

    # Reasoning effort modes (low vs high)
    rm_p = f"[Eval {run_tag}-modes] How many positive integers <= 500 are divisible by 3 or 5 but not 15? Show brief work and give the answer."
    r_low = chat(base_url, [{"role": "user", "content": rm_p}], max_tokens=1024, sampling=REC_SAMPLING, reasoning_effort="low", seed=seed_base + 412)
    r_high = chat(base_url, [{"role": "user", "content": rm_p}], max_tokens=1536, sampling=REC_SAMPLING, reasoning_effort="high", seed=seed_base + 413)
    mok = (len(r_high["reasoning"]) > len(r_low["reasoning"]) and "200" in r_low["content"] and "200" in r_high["content"])
    items["m5_modes"] = {"ok": mok, "low_r": len(r_low["reasoning"]), "high_r": len(r_high["reasoning"])}
    print(f"  [M5 modes] ok={mok} low_r={len(r_low['reasoning'])} high_r={len(r_high['reasoning'])}", flush=True)

    passed = sum(1 for v in items.values() if v["ok"])
    print(f"  ==> M5 Abilities/Format: {passed}/{len(items)}", flush=True)
    return {"passed": passed, "total": len(items), "items": items}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"=== EXTENDED QUALITY GATE V2 (tag={args.tag}, seed_base={args.seed_base}, workers={args.workers}) ===", flush=True)
    m1 = run_m1(args.base_url, args.tag, args.seed_base, args.workers)
    m2 = run_m2(args.base_url, args.tag, args.seed_base, args.workers)
    m3 = run_m3(args.base_url, args.tag, args.seed_base)
    m4 = run_m4(args.base_url, args.tag, args.seed_base, args.workers)
    m5 = run_m5(args.base_url, args.tag, args.seed_base)
    wall = round(time.perf_counter() - t0, 2)
    tot_pass = m1["passed"] + m2["passed"] + m3["passed"] + m4["passed"] + m5["passed"]
    tot_all = m1["total"] + m2["total"] + m3["total"] + m4["total"] + m5["total"]
    summary = {
        "tag": args.tag,
        "seed_base": args.seed_base,
        "wall_s": wall,
        "total_passed": tot_pass,
        "total_checks": tot_all,
        "m1_math": f"{m1['passed']}/{m1['total']}",
        "m2_code": f"{m2['passed']}/{m2['total']}",
        "m3_tool": f"{m3['passed']}/{m3['total']}",
        "m4_long": f"{m4['passed']}/{m4['total']} (loops={m4['loops']})",
        "m5_abilities": f"{m5['passed']}/{m5['total']}",
    }
    print(f"=== SUMMARY ({wall}s): {json.dumps(summary)} ===", flush=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "m1": m1, "m2": m2, "m3": m3, "m4": m4, "m5": m5}, f, indent=2)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
