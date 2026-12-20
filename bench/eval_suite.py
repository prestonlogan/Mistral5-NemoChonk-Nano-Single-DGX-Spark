#!/usr/bin/env python3
"""Unified benchmark and minimal reliable quality/ability gate for NemoChonk-Nano.

Runs against any OpenAI-compatible server (reference vLLM or Hibana).
Records realistic c1 decode, c4 concurrent decode, 4K/32K cold + 4K warm prefill,
TTFT, greedy logprob parity (Q1), verifiable reasoning+code (Q2), long-output
loop detection (Q3), and required abilities: 32K needles, vision, tools, reasoning modes (Q4).
"""

from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import io
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import httpx
from PIL import Image, ImageDraw

MODEL_DEFAULT = "mistralai/NemoChonk-Nano-95B-A7B-Preview"

# ---- Realistic benchmark panel (6 prompts: chat, reasoning, code) ----
BENCH_C1_PROMPTS = [
    ("chat_arch", "high",
     "Compare event-driven microservices with modular monoliths for a 15-person B2B SaaS team processing 200 requests per second. Give concrete failure modes, operational overhead, and a migration checklist."),
    ("reason_math", "high",
     "A fair 6-sided die is rolled repeatedly until the sum of all rolls is at least 12. Explain the dynamic programming recurrence for the expected number of rolls, compute the exact rational or 6-decimal value, and verify the boundary cases."),
    ("code_lru", "high",
     "Write a thread-safe TTL-aware LRU cache in Python 3.12 without external libraries. Include O(1) get/put, lazy plus periodic eviction, stats counters, and a brief analysis of lock contention under read-heavy workloads."),
    ("code_sql", "high",
     "Design a PostgreSQL schema and window-function query to compute rolling 7-day active users, 30-day retention cohorts, and sessionization with a 30-minute inactivity gap from an immutable events table. Explain the required indexes."),
    ("reason_sys", "high",
     "Explain how unified-memory GPU systems differ from discrete PCIe GPUs for large Mixture-of-Experts LLM inference, covering bandwidth bottlenecks, KV cache paging, speculative decoding verification costs, and OOM behavior."),
    ("chat_debug", "high",
     "A distributed key-value store using Raft shows periodic 4-second tail latency spikes every 5 minutes only on follower reads. Walk through the five most likely root causes and the exact telemetry needed to isolate each one."),
]

# ---- Q1: Greedy parity prompts (4 fixed prompts, temp=0, logprobs) ----
Q1_PROMPTS = [
    ("q1_chat", "high", "List the five largest moons in the Solar System in descending order of diameter, with one concise sentence each."),
    ("q1_math", "high", "Compute the exact number of positive integers n <= 1000 that are divisible by 3 or 5 but not by 15. Show each step and state the final integer."),
    ("q1_code", "high", "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges overlapping closed intervals and returns them sorted."),
    ("q1_json", "low", "Return a valid JSON object with keys `planet` (string), `moons` (integer), and `rings` (boolean) for Saturn. Output JSON only."),
]

# ---- Q2: Verifiable reasoning + code (8 items, recommended sampling) ----
Q2_MATH = [
    ("q2_math_1", "How many prime numbers are strictly less than 100? Put only the final integer inside \\boxed{...}.", "25"),
    ("q2_math_2", "Compute 37 * 43 + 19 * 21. Put only the final integer inside \\boxed{...}.", "1990"),
    ("q2_math_3", "How many distinct permutations of the letters of the word 'BANANA' exist? Put only the final integer inside \\boxed{...}.", "60"),
    ("q2_math_4", "A right triangle has legs of length 20 and 21. What is its perimeter? Put only the final integer inside \\boxed{...}.", "70"),
]

Q2_CODE = [
    ("q2_code_1",
     "Write a Python function `longest_increasing_subseq(nums: list[int]) -> int` returning the length of the longest strictly increasing subsequence in O(n log n) time. Output only a ```python code block.",
     "assert longest_increasing_subseq([]) == 0\nassert longest_increasing_subseq([10,9,2,5,3,7,101,18]) == 4\nassert longest_increasing_subseq([0,1,0,3,2,3]) == 4\nassert longest_increasing_subseq([7,7,7,7]) == 1\n"),
    ("q2_code_2",
     "Write a Python function `eval_rpn(tokens: list[str]) -> int` that evaluates Reverse Polish Notation supporting +, -, *, / with integer division truncating toward zero. Output only a ```python code block.",
     "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22\n"),
    ("q2_code_3",
     "Write a Python function `is_valid_bst(preorder: list[int]) -> bool` that returns True iff `preorder` is a valid preorder traversal of a Binary Search Tree with distinct integers. Output only a ```python code block.",
     "assert is_valid_bst([5,2,1,3,6]) is True\nassert is_valid_bst([5,2,6,1,3]) is False\nassert is_valid_bst([]) is True\nassert is_valid_bst([1,2,3,4]) is True\n"),
    ("q2_code_4",
     "Write a Python function `min_window(s: str, t: str) -> str` returning the shortest substring of `s` containing all characters of `t` with multiplicity (or '' if none). Output only a ```python code block.",
     "assert min_window('ADOBECODEBANC', 'ABC') == 'BANC'\nassert min_window('a', 'a') == 'a'\nassert min_window('a', 'aa') == ''\nassert min_window('ab', 'b') == 'b'\n"),
]

# ---- Q3: Long sampled output loop detection (4 prompts, max_tokens=2048) ----
Q3_LONG = [
    ("q3_arch",
     "Write a thorough technical design document (about 1,200 words) for a single-node write-ahead log (WAL) and LSM-tree storage engine in Rust. Cover file layout, CRC framing, compaction triggers, crash recovery, and benchmark methodology."),
    ("q3_code",
     "Implement a complete, self-contained Python 3.12 async HTTP/1.1 connection pool and circuit breaker module with docstrings, type hints, exponential backoff with jitter, half-open probing, and unit tests using asyncio."),
    ("q3_derivation",
     "Give a detailed step-by-step derivation of FlashAttention-2's online softmax tiling algorithm, including memory complexity proofs, exact rescaling equations for blockwise lse updates, and backward pass recomputation."),
    ("q3_analysis",
     "Write a comprehensive guide comparing B-trees, Bw-trees, and Fractal Trees across NVMe SSDs, covering write amplification, latch crabbing vs lock-free mapping tables, range scan locality, and garbage collection."),
]


def _extract_reasoning(obj: dict) -> str:
    return obj.get("reasoning_content") or obj.get("reasoning") or ""


def stream_chat(
    client: httpx.Client,
    base_url: str,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int = 512,
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float | None = 0.005,
    reasoning_effort: str | None = "high",
    seed: int | None = None,
    tools: list[dict] | None = None,
    logprobs: bool = False,
    top_logprobs: int | None = None,
    timeout: float = 600.0,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if min_p is not None and temperature > 0:
        payload["min_p"] = min_p
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if seed is not None:
        payload["seed"] = seed
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if logprobs:
        payload["logprobs"] = True
        if top_logprobs is not None:
            payload["top_logprobs"] = top_logprobs

    t0 = time.perf_counter()
    t_first = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_acc: dict[int, dict] = {}
    token_logprobs: list[dict] = []
    usage: dict = {}
    finish_reason = None

    with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, timeout=timeout) as resp:
        if resp.status_code != 200:
            body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status_code}: {body[:500]}")
        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            rc = _extract_reasoning(delta)
            cc = delta.get("content") or ""
            tc = delta.get("tool_calls") or []
            if (rc or cc or tc) and t_first is None:
                t_first = time.perf_counter()
            if rc:
                reasoning_parts.append(rc)
            if cc:
                content_parts.append(cc)
            for item in tc:
                idx = item.get("index", 0)
                slot = tool_calls_acc.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if item.get("id"):
                    slot["id"] = item["id"]
                fn = item.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
            lp = c0.get("logprobs")
            if lp and lp.get("content"):
                for entry in lp["content"]:
                    token_logprobs.append({
                        "token": entry.get("token"),
                        "logprob": entry.get("logprob"),
                        "top": [
                            {"token": t.get("token"), "logprob": t.get("logprob")}
                            for t in (entry.get("top_logprobs") or [])
                        ],
                    })

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    ttft_s = t_first - t0
    gen_s = max(t_end - t_first, 1e-6)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    decode_tps = (max(completion_tokens - 1, 0) / gen_s) if completion_tokens > 1 else 0.0
    prefill_tps = (prompt_tokens / ttft_s) if (prompt_tokens > 0 and ttft_s > 0) else 0.0

    tool_calls = [tool_calls_acc[i] for i in sorted(tool_calls_acc)]
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "wall_s": round(t_end - t0, 3),
        "gen_s": round(gen_s, 3),
        "decode_tps": round(decode_tps, 2),
        "prefill_tps": round(prefill_tps, 1),
        "logprobs": token_logprobs if logprobs else None,
    }


def detect_loop(text: str, finish_reason: str | None) -> dict:
    """Detect repetitive looping or degeneration in generated output."""
    words = re.findall(r"\S+", text)
    max_shingle = 0
    worst_shingle = ""
    if len(words) >= 12:
        counts = collections.Counter(tuple(words[i : i + 12]) for i in range(len(words) - 11))
        if counts:
            worst_tup, max_shingle = counts.most_common(1)[0]
            worst_shingle = " ".join(worst_tup)

    tail = text[-800:] if len(text) > 800 else text
    tail_repeat = 0
    if len(tail) >= 240:
        for blk in (32, 64, 96):
            pat = tail[-blk:]
            if pat.strip():
                c = tail.count(pat)
                if c > tail_repeat:
                    tail_repeat = c

    tail_words = words[-200:]
    uniq_ratio = 1.0
    if len(tail_words) >= 40:
        grams = [tuple(tail_words[i : i + 4]) for i in range(len(tail_words) - 3)]
        uniq_ratio = len(set(grams)) / max(len(grams), 1)

    looped = (max_shingle >= 5) or (tail_repeat >= 4) or (finish_reason == "length" and uniq_ratio < 0.35)
    return {
        "looped": looped,
        "max_12gram": max_shingle,
        "worst_12gram": worst_shingle[:120] if max_shingle >= 3 else "",
        "tail_repeat": tail_repeat,
        "tail_uniq_4gram_ratio": round(uniq_ratio, 3),
        "word_count": len(words),
    }


def make_synthetic_image_b64() -> str:
    """Deterministic 512x384 PNG: 3 red circles, 2 blue squares, crisp block digits '7349'."""
    img = Image.new("RGB", (512, 384), (255, 255, 255))
    d = ImageDraw.Draw(img)
    for cx in (75, 165, 255):
        d.ellipse((cx - 30, 50, cx + 30, 110), fill=(220, 30, 30), outline=(140, 0, 0), width=3)
    for sx in (335, 425):
        d.rectangle((sx - 28, 52, sx + 28, 108), fill=(30, 80, 220), outline=(0, 30, 140), width=3)
    segs = {
        "7": ("a", "b", "c"),
        "3": ("a", "b", "g", "c", "d"),
        "4": ("f", "g", "b", "c"),
        "9": ("a", "b", "c", "d", "f", "g"),
    }
    x0, y0, w, h, t = 86, 180, 62, 130, 14
    for idx, ch in enumerate("7349"):
        ox = x0 + idx * 92
        boxes = {
            "a": (ox, y0, ox + w, y0 + t),
            "b": (ox + w - t, y0, ox + w, y0 + h // 2),
            "c": (ox + w - t, y0 + h // 2, ox + w, y0 + h),
            "d": (ox, y0 + h - t, ox + w, y0 + h),
            "e": (ox, y0 + h // 2, ox + t, y0 + h),
            "f": (ox, y0, ox + t, y0 + h // 2),
            "g": (ox, y0 + h // 2 - t // 2, ox + w, y0 + h // 2 + t // 2),
        }
        for s in segs[ch]:
            d.rectangle(boxes[s], fill=(15, 15, 15))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_long_doc(target_tokens: int, tag: str, needles: list[tuple[float, str]] | None = None) -> str:
    """Deterministic realistic log/report text sized roughly to target_tokens."""
    base_paras = [
        "Telemetry digest for cluster node {k}: thermal margin remained stable across rack zones while NVMe queue depth hovered near nominal throughput limits during periodic checkpoint compaction and index verification.",
        "Distributed scheduler note {k}: batch admission balanced interactive latency against long-context prefill chunks, ensuring fair queue residency across concurrent tenants without triggering memory pressure alerts.",
        "Storage compaction summary {k}: manifest snapshots verified checksum continuity across immutable segment files, confirming zero bit-rot anomalies and predictable tail read latency under mixed sequential workloads.",
        "Network fabric audit {k}: flow-control counters reported balanced link utilization with negligible retransmission rates, keeping inter-service RPC p99 latencies within target operating envelopes.",
    ]
    n_paras = max(10, target_tokens // 40)
    lines = [f"Document ID: {tag}. Read carefully and answer the question at the end.\n"]
    needle_pos = {}
    if needles:
        for frac, text in needles:
            needle_pos[int(n_paras * frac)] = text
    for i in range(n_paras):
        lines.append(base_paras[i % len(base_paras)].format(k=i + 1))
        if i in needle_pos:
            lines.append(needle_pos[i])
    return "\n".join(lines)


def run_bench(client: httpx.Client, base_url: str, model: str) -> dict:
    run_tag = uuid.uuid4().hex[:8]
    _ = stream_chat(
        client, base_url, model,
        [{"role": "user", "content": f"[{run_tag}-w] Reply with one short sentence confirming readiness."}],
        max_tokens=32, temperature=1.0, top_p=1.0, min_p=0.005, reasoning_effort="low", seed=1,
    )

    c1_rows = []
    for i, (name, effort, prompt) in enumerate(BENCH_C1_PROMPTS):
        res = stream_chat(
            client, base_url, model,
            [{"role": "user", "content": f"[Session {run_tag}-{i}] {prompt}"}],
            max_tokens=512, temperature=1.0, top_p=1.0, min_p=0.005, reasoning_effort=effort, seed=100 + i,
        )
        loop = detect_loop(res["reasoning"] + "\n" + res["content"], res["finish_reason"])
        c1_rows.append({
            "name": name, "effort": effort,
            "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
            "ttft_ms": res["ttft_ms"], "decode_tps": res["decode_tps"],
            "wall_s": res["wall_s"], "finish_reason": res["finish_reason"], "looped": loop["looped"],
        })
        print(f"  [c1 {name}] tok={res['completion_tokens']} ttft={res['ttft_ms']}ms decode={res['decode_tps']} tok/s looped={loop['looped']}", flush=True)

    c1_tps_list = [r["decode_tps"] for r in c1_rows]
    c1_ttft_list = [r["ttft_ms"] for r in c1_rows]

    c4_prompts = BENCH_C1_PROMPTS[:4]
    t_c4_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(
                stream_chat, client, base_url, model,
                [{"role": "user", "content": f"[C4-{run_tag}-{i}] {prompt}"}],
                max_tokens=384, temperature=1.0, top_p=1.0, min_p=0.005, reasoning_effort=effort, seed=200 + i,
            )
            for i, (_, effort, prompt) in enumerate(c4_prompts)
        ]
        c4_results = [f.result() for f in futs]
    t_c4_wall = time.perf_counter() - t_c4_start
    c4_total_toks = sum(r["completion_tokens"] for r in c4_results)
    c4_agg_tps = round(c4_total_toks / max(t_c4_wall, 1e-6), 2)
    print(f"  [c4] total_tok={c4_total_toks} wall={t_c4_wall:.2f}s agg={c4_agg_tps} tok/s", flush=True)

    doc_4k = build_long_doc(4096, f"pf4k-{run_tag}")
    pf4k_cold = stream_chat(
        client, base_url, model,
        [{"role": "user", "content": doc_4k + "\nSummarize the cluster health in one sentence."}],
        max_tokens=32, temperature=0.0, top_p=1.0, min_p=None, reasoning_effort="low",
    )
    pf4k_warm = stream_chat(
        client, base_url, model,
        [{"role": "user", "content": doc_4k + "\nList any thermal issues in one sentence."}],
        max_tokens=32, temperature=0.0, top_p=1.0, min_p=None, reasoning_effort="low",
    )
    doc_32k = build_long_doc(32768, f"pf32k-{run_tag}")
    pf32k_cold = stream_chat(
        client, base_url, model,
        [{"role": "user", "content": doc_32k + "\nSummarize the cluster health in one sentence."}],
        max_tokens=32, temperature=0.0, top_p=1.0, min_p=None, reasoning_effort="low",
    )
    print(f"  [prefill] 4K cold: {pf4k_cold['prompt_tokens']} tok in {pf4k_cold['ttft_ms']}ms ({pf4k_cold['prefill_tps']} tok/s) | "
          f"4K warm: cached={pf4k_warm['cached_tokens']} ttft={pf4k_warm['ttft_ms']}ms | "
          f"32K cold: {pf32k_cold['prompt_tokens']} tok in {pf32k_cold['ttft_ms']}ms ({pf32k_cold['prefill_tps']} tok/s)", flush=True)

    return {
        "c1_median_tps": round(statistics.median(c1_tps_list), 2),
        "c1_min_tps": min(c1_tps_list),
        "c1_max_tps": max(c1_tps_list),
        "c1_median_ttft_ms": round(statistics.median(c1_ttft_list), 2),
        "c1_rows": c1_rows,
        "c4_agg_tps": c4_agg_tps,
        "c4_wall_s": round(t_c4_wall, 3),
        "c4_total_tokens": c4_total_toks,
        "prefill_4k_cold": {k: pf4k_cold[k] for k in ("prompt_tokens", "ttft_ms", "prefill_tps", "cached_tokens")},
        "prefill_4k_warm": {k: pf4k_warm[k] for k in ("prompt_tokens", "ttft_ms", "prefill_tps", "cached_tokens")},
        "prefill_32k_cold": {k: pf32k_cold[k] for k in ("prompt_tokens", "ttft_ms", "prefill_tps", "cached_tokens")},
    }


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def run_q1_greedy(client: httpx.Client, base_url: str, model: str) -> dict:
    rows = []
    for name, effort, prompt in Q1_PROMPTS:
        res = stream_chat(
            client, base_url, model,
            [{"role": "user", "content": prompt}],
            max_tokens=256, temperature=0.0, top_p=1.0, min_p=None, reasoning_effort=effort,
            logprobs=True, top_logprobs=5,
        )
        rows.append({
            "name": name, "effort": effort,
            "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
            "finish_reason": res["finish_reason"],
            "reasoning": res["reasoning"], "content": res["content"],
            "logprobs": res["logprobs"],
        })
        print(f"  [Q1 {name}] tok={res['completion_tokens']} content_preview={res['content'][:80]!r}", flush=True)
    return {"items": rows}


def run_gate(client: httpx.Client, base_url: str, model: str) -> dict:
    q1 = run_q1_greedy(client, base_url, model)

    q2_rows = []
    q2_pass = 0
    for idx, (name, prompt, expected) in enumerate(Q2_MATH):
        res = stream_chat(
            client, base_url, model,
            [{"role": "user", "content": prompt}],
            max_tokens=1536, temperature=1.0, top_p=1.0, min_p=0.005, reasoning_effort="high", seed=300 + idx,
        )
        m = re.findall(r"\\boxed\{([^}]+)\}", res["content"])
        got = m[-1].strip().replace(",", "") if m else ""
        ok = (got == expected)
        q2_pass += int(ok)
        q2_rows.append({"name": name, "ok": ok, "expected": expected, "got": got, "tokens": res["completion_tokens"]})
        print(f"  [Q2 {name}] ok={ok} got={got!r} expected={expected!r} tok={res['completion_tokens']}", flush=True)

    for idx, (name, prompt, test_code) in enumerate(Q2_CODE):
        res = stream_chat(
            client, base_url, model,
            [{"role": "user", "content": prompt}],
            max_tokens=1536, temperature=1.0, top_p=1.0, min_p=0.005, reasoning_effort="high", seed=310 + idx,
        )
        code = _extract_code(res["content"])
        ok = False
        err = ""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(code + "\n\n" + test_code + "\nprint('PASS')\n")
            tpath = tf.name
        try:
            proc = subprocess.run([sys.executable, tpath], capture_output=True, text=True, timeout=10)
            ok = (proc.returncode == 0 and "PASS" in proc.stdout)
            err = (proc.stderr or proc.stdout)[-200:] if not ok else ""
        except Exception as e:
            err = str(e)
        finally:
            Path(tpath).unlink(missing_ok=True)
        q2_pass += int(ok)
        q2_rows.append({"name": name, "ok": ok, "err": err, "tokens": res["completion_tokens"]})
        print(f"  [Q2 {name}] ok={ok} tok={res['completion_tokens']} err={err[:80]!r}", flush=True)

    q3_rows = []
    q3_loops = 0
    for idx, (name, prompt) in enumerate(Q3_LONG):
        res = stream_chat(
            client, base_url, model,
            [{"role": "user", "content": prompt}],
            max_tokens=2048, temperature=1.0, top_p=1.0, min_p=0.005, reasoning_effort="high", seed=400 + idx,
        )
        loop_r = detect_loop(res["reasoning"], res["finish_reason"])
        loop_c = detect_loop(res["content"], res["finish_reason"])
        loop_all = detect_loop(res["reasoning"] + "\n" + res["content"], res["finish_reason"])
        looped = loop_r["looped"] or loop_c["looped"] or loop_all["looped"]
        q3_loops += int(looped)
        q3_rows.append({
            "name": name, "tokens": res["completion_tokens"], "finish_reason": res["finish_reason"],
            "looped": looped, "reasoning_loop": loop_r, "content_loop": loop_c,
        })
        print(f"  [Q3 {name}] tok={res['completion_tokens']} finish={res['finish_reason']} looped={looped} max12={loop_all['max_12gram']} tail_rep={loop_all['tail_repeat']}", flush=True)

    run_tag = uuid.uuid4().hex[:8]
    needles = [
        (0.15, "CRITICAL AUDIT RECORD ALPHA: The alpha passkey is ORBIT-4829."),
        (0.50, "CRITICAL AUDIT RECORD BETA: The beta passkey is CEDAR-9173."),
        (0.85, "CRITICAL AUDIT RECORD GAMMA: The gamma passkey is QUARTZ-6051."),
    ]
    needle_doc = build_long_doc(32000, f"needle-{run_tag}", needles=needles)
    res_needle = stream_chat(
        client, base_url, model,
        [{"role": "user", "content": needle_doc + "\nExtract the alpha, beta, and gamma passkeys verbatim."}],
        max_tokens=256, temperature=0.0, top_p=1.0, min_p=None, reasoning_effort="low",
    )
    needle_hits = [k for k in ("ORBIT-4829", "CEDAR-9173", "QUARTZ-6051") if k in res_needle["content"]]
    needle_ok = (len(needle_hits) == 3)
    print(f"  [Q4 needle 32K] prompt_tok={res_needle['prompt_tokens']} hits={len(needle_hits)}/3 ok={needle_ok}", flush=True)

    img_b64 = make_synthetic_image_b64()
    res_vis = stream_chat(
        client, base_url, model,
        [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                {"type": "text", "text": 'Look closely at the image. Reply with JSON only: {"number": "<4 digits shown>", "red_circles": <int>, "blue_squares": <int>}.'},
            ],
        }],
        max_tokens=1024, temperature=0.0, top_p=1.0, min_p=None, reasoning_effort="low",
    )
    vis_ok = False
    try:
        m = re.search(r"\{.*?\}", res_vis["content"], re.S)
        vj = json.loads(m.group(0)) if m else {}
        vis_ok = (str(vj.get("number", "")).strip() == "7349" and int(vj.get("red_circles", -1)) == 3 and int(vj.get("blue_squares", -1)) == 2)
    except Exception:
        vis_ok = False
    print(f"  [Q4 vision] ok={vis_ok} content={res_vis['content'][:120]!r}", flush=True)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current temperature in Celsius for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "convert_currency",
                "description": "Convert an amount between two currency codes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "from_currency": {"type": "string"},
                        "to_currency": {"type": "string"},
                    },
                    "required": ["amount", "from_currency", "to_currency"],
                },
            },
        },
    ]
    t1_msgs = [{"role": "user", "content": "What is the current weather in Tokyo? Use the tool."}]
    res_t1 = stream_chat(
        client, base_url, model, t1_msgs,
        max_tokens=512, temperature=0.0, top_p=1.0, min_p=None, reasoning_effort="low", tools=tools,
    )
    tc_ok = False
    tc_turn2_ok = False
    if res_t1["tool_calls"]:
        tc0 = res_t1["tool_calls"][0]
        try:
            args = json.loads(tc0["function"]["arguments"])
        except Exception:
            args = {}
        tc_ok = (tc0["function"]["name"] == "get_weather" and "tokyo" in str(args.get("city", "")).lower())
        if tc_ok:
            t2_msgs = [
                *t1_msgs,
                {"role": "assistant", "content": res_t1["content"] or None, "tool_calls": res_t1["tool_calls"]},
                {"role": "tool", "tool_call_id": tc0["id"] or "call_0001", "name": "get_weather", "content": '{"city": "Tokyo", "temp_c": 14, "condition": "clear"}'},
            ]
            res_t2 = stream_chat(
                client, base_url, model, t2_msgs,
                max_tokens=256, temperature=0.0, top_p=1.0, min_p=None, reasoning_effort="low", tools=tools,
            )
            tc_turn2_ok = ("14" in res_t2["content"])
    print(f"  [Q4 tool_call] call_ok={tc_ok} turn2_ok={tc_turn2_ok} calls={res_t1['tool_calls']}", flush=True)

    rm_prompt = "Find all real values of x such that x^3 - 6x^2 + 11x - 6 = 0 and verify each root."
    res_low = stream_chat(
        client, base_url, model, [{"role": "user", "content": rm_prompt}],
        max_tokens=1024, temperature=0.0, top_p=1.0, min_p=None, reasoning_effort="low",
    )
    res_max = stream_chat(
        client, base_url, model, [{"role": "user", "content": rm_prompt}],
        max_tokens=1536, temperature=0.0, top_p=1.0, min_p=None, reasoning_effort="max",
    )
    rm_ok = (
        bool(res_low["reasoning"].strip()) and bool(res_low["content"].strip())
        and bool(res_max["reasoning"].strip()) and bool(res_max["content"].strip())
        and all(k in res_low["content"] for k in ("1", "2", "3"))
        and all(k in res_max["content"] for k in ("1", "2", "3"))
    )
    print(f"  [Q4 reasoning_modes] ok={rm_ok} low_r_len={len(res_low['reasoning'])} max_r_len={len(res_max['reasoning'])}", flush=True)

    return {
        "q1_greedy": q1,
        "q2_score": q2_pass,
        "q2_total": len(Q2_MATH) + len(Q2_CODE),
        "q2_rows": q2_rows,
        "q3_loops": q3_loops,
        "q3_total": len(Q3_LONG),
        "q3_rows": q3_rows,
        "q4_abilities": {
            "needle_32k": {"ok": needle_ok, "hits": needle_hits, "prompt_tokens": res_needle["prompt_tokens"], "content": res_needle["content"][:300]},
            "vision": {"ok": vis_ok, "content": res_vis["content"][:300]},
            "tool_calling": {"ok": tc_ok and tc_turn2_ok, "call_ok": tc_ok, "turn2_ok": tc_turn2_ok, "tool_calls": res_t1["tool_calls"]},
            "reasoning_modes": {
                "ok": rm_ok,
                "low_reasoning_chars": len(res_low["reasoning"]),
                "max_reasoning_chars": len(res_max["reasoning"]),
            },
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--mode", choices=["bench", "gate", "q1", "all"], default="all")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = {"url": args.url, "model": args.model, "mode": args.mode, "started_unix": time.time()}
    with httpx.Client() as client:
        if args.mode in ("bench", "all"):
            print("=== BENCH ===", flush=True)
            out["bench"] = run_bench(client, args.url, args.model)
        if args.mode == "q1":
            print("=== Q1 GREEDY ===", flush=True)
            out["q1_greedy"] = run_q1_greedy(client, args.url, args.model)
        if args.mode in ("gate", "all"):
            print("=== QUALITY & ABILITY GATE ===", flush=True)
            out["gate"] = run_gate(client, args.url, args.model)
    out["ended_unix"] = time.time()
    out["elapsed_s"] = round(out["ended_unix"] - out["started_unix"], 2)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Wrote {args.out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
