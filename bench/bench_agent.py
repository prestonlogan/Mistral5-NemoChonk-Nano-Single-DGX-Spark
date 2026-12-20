#!/usr/bin/env python3
"""Agent-turn speed: multi-turn coding tasks with tools, one at a time.

Four tasks, two passes. In each task the model first calls a tool, then gets the
result and continues the task. Reported speed is output tokens over decode
time for both turns; the headline is the median of the eight runs. These are the
same tasks as in the Qwen4-35B recipes, with this model's own sampling settings.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_URL = os.environ.get("URL", "http://127.0.0.1:8000")
DEFAULT_MODEL = os.environ.get("SERVED_MODEL_NAME", "NemoChonk-Nano-95B")

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 source file from the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative repository path"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search repository files with a regular expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "glob": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact snippet in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_s": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a directory.",
            "parameters": {
                "type": "object",
                "properties": {"directory": {"type": "string"}},
                "required": ["directory"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Show uncommitted git changes.",
            "parameters": {
                "type": "object",
                "properties": {"staged": {"type": "boolean"}},
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are a senior systems engineer working inside a coding agent harness. "
    "You have six tools available. Think carefully before acting. When inspecting "
    "a repository, call the right tool with valid JSON arguments. When you already "
    "have the tool output, synthesize a concrete fix, patch, or root-cause analysis "
    "without repeating unnecessary tool calls."
)

# Each scenario has a realistic multi-turn prefix (with tool calls and tool outputs)
# followed by 2 live turns where the model must (turn 1) call a tool or analyze,
# then (turn 2) receive a fixed tool result / follow-up prompt and produce a full
# technical solution.
SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "agent_retry_bug",
        "turns": [
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "Our HTTP worker pool in src/http_pool.py hangs under 429 rate limits "
                            "and leaks connections on retries. Inspect src/http_pool.py and search "
                            "for Retry-After handling before proposing any edit."
                        ),
                    },
                ],
                "expect_tool": True,
                "max_tokens": 768,
            },
            {
                "tool_result": json.dumps(
                    {
                        "path": "src/http_pool.py",
                        "content": (
                            "import time, urllib.request, urllib.error\n"
                            "class Pool:\n"
                            "    def __init__(self, max_retries=5, base_backoff=0.5):\n"
                            "        self.max_retries = max_retries\n"
                            "        self.base_backoff = base_backoff\n"
                            "        self.open_conns = []\n"
                            "    def fetch(self, url):\n"
                            "        attempt = 0\n"
                            "        while attempt <= self.max_retries:\n"
                            "            try:\n"
                            "                resp = urllib.request.urlopen(url)\n"
                            "                self.open_conns.append(resp)\n"
                            "                return resp.read()\n"
                            "            except urllib.error.HTTPError as e:\n"
                            "                if e.code == 429:\n"
                            "                    ra = e.headers.get('Retry-After', '0')\n"
                            "                    time.sleep(int(ra))\n"
                            "                    continue\n"
                            "                attempt += 1\n"
                            "                time.sleep(self.base_backoff * (2 ** attempt))\n"
                        ),
                    }
                ),
                "followup": (
                    "You now have the full contents of src/http_pool.py. Identify every bug "
                    "(infinite loop on 429, Retry-After HTTP-date parsing, missing timeout, "
                    "connection leaks, swallowed final error) and write the complete fixed "
                    "Pool class in Python with clean context management and unit test cases."
                ),
                "expect_tool": False,
                "max_tokens": 1536,
            },
        ],
    },
    {
        "id": "agent_kv_allocator",
        "turns": [
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "Check tests/test_block_manager.py by reading it, because our paged KV "
                            "block allocator failed with refcount underflow after prefix eviction."
                        ),
                    },
                ],
                "expect_tool": True,
                "max_tokens": 768,
            },
            {
                "tool_result": json.dumps(
                    {
                        "path": "tests/test_block_manager.py",
                        "content": (
                            "def test_evict_shared_prefix():\n"
                            "    mgr = BlockManager(num_blocks=4, block_size=16)\n"
                            "    s1 = mgr.allocate_prefix([1,2,3,4], hash_key='p0')\n"
                            "    s2 = mgr.allocate_prefix([1,2,3,4], hash_key='p0')\n"
                            "    mgr.free_sequence(s1)\n"
                            "    mgr.evict_lru(1)  # bug: evicts p0 even though s2 holds ref\n"
                            "    assert mgr.refcount('p0') == 1\n"
                            "    mgr.free_sequence(s2)\n"
                            "    assert mgr.free_count() == 4\n"
                        ),
                    }
                ),
                "followup": (
                    "Explain the root cause of the refcount underflow and write a self-contained "
                    "Python BlockManager implementation with LRU eviction of zero-refcount cached "
                    "prefix blocks, O(1) touch/evict using OrderedDict, and invariants that pass "
                    "this test plus two edge-case tests."
                ),
                "expect_tool": False,
                "max_tokens": 1536,
            },
        ],
    },
    {
        "id": "agent_sql_migration",
        "turns": [
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "List files under migrations/ so we can plan a zero-downtime Postgres "
                            "migration that backfills tenant_id on a 90M-row events table."
                        ),
                    },
                ],
                "expect_tool": True,
                "max_tokens": 768,
            },
            {
                "tool_result": json.dumps(
                    {
                        "directory": "migrations",
                        "files": [
                            "001_init.sql",
                            "002_events_partitioned.sql",
                            "003_add_org_index.sql",
                        ],
                    }
                ),
                "followup": (
                    "Provide a concrete four-phase zero-downtime PostgreSQL migration plan "
                    "with exact SQL statements (nullable column, batched backfill script in "
                    "Python, NOT VALID check constraint + VALIDATE CONSTRAINT, CONCURRENTLY "
                    "index creation, and rollback steps) avoiding long ACCESS EXCLUSIVE locks."
                ),
                "expect_tool": False,
                "max_tokens": 1536,
            },
        ],
    },
    {
        "id": "agent_cuda_align",
        "turns": [
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "Search the codebase for 'indexer_compress_ratio' to find where sparse "
                            "attention prefill chunks are split and why non-multiple-of-4 chunks assert."
                        ),
                    },
                ],
                "expect_tool": True,
                "max_tokens": 768,
            },
            {
                "tool_result": json.dumps(
                    {
                        "matches": [
                            "engine/scheduler.py:142: chunk_len = min(rem, max_batched_tokens)",
                            "attention/qsa.py:88: assert (prefix_len % indexer_compress_ratio) == 0",
                            "attention/qsa.py:91: n_blocks = (prefix_len + q_len) // 4",
                        ]
                    }
                ),
                "followup": (
                    "Design the fix for both the scheduler and QSA indexer metadata builder so "
                    "that partial prefix hits, chunked prefill splits, and speculative rollbacks "
                    "never violate the 4-token block alignment invariant. Include exact Python "
                    "pseudocode for the chunk-alignment helper and 4 unit test cases covering "
                    "prompt lengths 2047, 2048, 2051, and 2052."
                ),
                "expect_tool": False,
                "max_tokens": 1536,
            },
        ],
    },
]


def detect_repetition(text: str) -> tuple[bool, str | None]:
    """Detect looping or degenerate repetition in reasoning or final content."""
    if not text:
        return False, None
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    streak = 1
    for i in range(1, len(lines)):
        a = re.sub(r"^\d+[\.\)\-:]\s*", "", lines[i - 1]).lower()
        b = re.sub(r"^\d+[\.\)\-:]\s*", "", lines[i]).lower()
        if len(a) >= 6 and a == b:
            streak += 1
            if streak >= 4:
                return True, f"repeated_line@{i - 2}"
        else:
            streak = 1
    words = text.split()
    if len(words) >= 64:
        counts: dict[str, int] = {}
        for i in range(len(words) - 12):
            gram = " ".join(words[i : i + 12])
            counts[gram] = counts.get(gram, 0) + 1
            if counts[gram] >= 4:
                return True, f"ngram12@{i}"
    return False, None


def get_mem_available_gib() -> float | None:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 * 1024), 2)
    except OSError:
        return None
    return None


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 1024,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | None = None,
    reasoning_effort: str | None = None,
    extra_body: dict[str, Any] | None = None,
    timeout: int = 900,
) -> dict[str, Any]:
    """Stream one /v1/chat/completions request and collect exact timing and outputs."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature is not None:
        body["temperature"] = temperature
    if top_p is not None:
        body["top_p"] = top_p
    if top_k is not None:
        body["top_k"] = top_k
    if seed is not None:
        body["seed"] = seed
    if tools is not None:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if extra_body:
        body.update(extra_body)

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            d = json.loads(payload)
            if d.get("usage"):
                usage = d["usage"]
            for choice in d.get("choices") or []:
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                cc = delta.get("content")
                tcs = delta.get("tool_calls")
                emitted = False
                if rc:
                    reasoning_parts.append(rc)
                    emitted = True
                if cc:
                    content_parts.append(cc)
                    emitted = True
                if tcs:
                    emitted = True
                    for tc in tcs:
                        idx = tc.get("index", 0)
                        slot = tool_calls_by_idx.setdefault(
                            idx,
                            {
                                "id": tc.get("id") or f"call_{idx}",
                                "type": tc.get("type") or "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]
                if emitted:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1

    t_end = time.perf_counter()
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    cached_tokens = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    )
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = (t_last - t_first) if (t_first is not None and t_last is not None) else 0.0
    decode_tok_s = (
        (completion_tokens - 1) / decode_s
        if (completion_tokens > 1 and decode_s > 0)
        else 0.0
    )
    e2e_tok_s = completion_tokens / (t_end - t0) if (t_end > t0 and completion_tokens > 0) else 0.0
    prefill_tok_s = prompt_tokens / ttft if (ttft > 0 and prompt_tokens > 0) else 0.0

    tool_calls = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "chunks": chunks,
        "ttft_s": round(ttft, 4),
        "decode_s": round(decode_s, 4),
        "wall_s": round(t_end - t0, 4),
        "decode_tok_s": round(decode_tok_s, 2),
        "e2e_tok_s": round(e2e_tok_s, 2),
        "prefill_tok_s": round(prefill_tok_s, 1),
        "t_start": t0,
        "t_first": t_first,
        "t_last": t_last,
    }


def run_scenario(
    base_url: str,
    model: str,
    scenario: dict[str, Any],
    seed_base: int,
) -> dict[str, Any]:
    turn0 = scenario["turns"][0]
    turn1 = scenario["turns"][1]

    # Turn 1: agent decides tool call with thinking on
    r0 = stream_chat(
        base_url,
        model,
        turn0["messages"],
        max_tokens=turn0["max_tokens"],
        temperature=1.0,
        top_p=1.0,
        extra_body={"min_p": 0.005},
        seed=seed_base,
        tools=AGENT_TOOLS,
        tool_choice="auto",
        reasoning_effort="high",
    )
    called_tool = bool(r0["tool_calls"])
    if called_tool:
        tc0 = r0["tool_calls"][0]
        call_id = tc0["id"]
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": r0["content"] or "",
            "tool_calls": [tc0],
        }
        messages_t1 = list(turn0["messages"]) + [
            assistant_msg,
            {"role": "tool", "tool_call_id": call_id, "content": turn1["tool_result"]},
            {"role": "user", "content": turn1["followup"]},
        ]
    else:
        # Fallback if model did not emit a tool call: still complete turn 2 cleanly
        messages_t1 = list(turn0["messages"]) + [
            {"role": "assistant", "content": r0["content"] or ""},
            {
                "role": "user",
                "content": f"Tool output:\n{turn1['tool_result']}\n\n{turn1['followup']}",
            },
        ]

    # Turn 2: synthesis & code generation with thinking on
    r1 = stream_chat(
        base_url,
        model,
        messages_t1,
        max_tokens=turn1["max_tokens"],
        temperature=1.0,
        top_p=1.0,
        extra_body={"min_p": 0.005},
        seed=seed_base + 1,
        tools=AGENT_TOOLS,
        tool_choice="auto",
        reasoning_effort="high",
    )

    deg0 = detect_repetition(r0["reasoning"])[0] or detect_repetition(r0["content"])[0]
    deg1 = detect_repetition(r1["reasoning"])[0] or detect_repetition(r1["content"])[0]
    total_tok = r0["completion_tokens"] + r1["completion_tokens"]
    total_dec_s = r0["decode_s"] + r1["decode_s"]
    weighted_tok_s = (
        (max(r0["completion_tokens"] - 1, 0) + max(r1["completion_tokens"] - 1, 0)) / total_dec_s
        if total_dec_s > 0
        else 0.0
    )
    return {
        "scenario": scenario["id"],
        "called_tool_turn1": called_tool,
        "degenerated": deg0 or deg1,
        "total_completion_tokens": total_tok,
        "weighted_decode_tok_s": round(weighted_tok_s, 2),
        "turn1": {
            "decode_tok_s": r0["decode_tok_s"],
            "ttft_s": r0["ttft_s"],
            "prompt_tokens": r0["prompt_tokens"],
            "cached_tokens": r0["cached_tokens"],
            "completion_tokens": r0["completion_tokens"],
            "finish_reason": r0["finish_reason"],
            "tool_calls": [tc["function"]["name"] for tc in r0["tool_calls"]],
        },
        "turn2": {
            "decode_tok_s": r1["decode_tok_s"],
            "ttft_s": r1["ttft_s"],
            "prompt_tokens": r1["prompt_tokens"],
            "cached_tokens": r1["cached_tokens"],
            "completion_tokens": r1["completion_tokens"],
            "finish_reason": r1["finish_reason"],
            "tool_calls": [tc["function"]["name"] for tc in r1["tool_calls"]],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", help="Output JSON path")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--reps", type=int, default=2, help="Full passes over 4 scenarios (default 2 = 8 trajectories)")
    args = ap.parse_args()

    # Warmup (discarded)
    stream_chat(
        args.url,
        args.model,
        [{"role": "user", "content": "Say ok."}],
        max_tokens=16,
        temperature=0,
    )

    mem_start = get_mem_available_gib()
    trajectories = []
    for rep in range(args.reps):
        for s_idx, sc in enumerate(SCENARIOS):
            seed_base = 1000 + rep * 100 + s_idx * 10
            tr = run_scenario(args.url, args.model, sc, seed_base)
            tr["rep"] = rep
            trajectories.append(tr)
            print(
                f"[agent] rep={rep} {sc['id']:20s}: decode={tr['weighted_decode_tok_s']:6.2f} tok/s "
                f"(t1={tr['turn1']['decode_tok_s']:5.1f} tool={tr['called_tool_turn1']} "
                f"t2={tr['turn2']['decode_tok_s']:5.1f} tok={tr['total_completion_tokens']} deg={tr['degenerated']})",
                flush=True,
            )

    speeds = [t["weighted_decode_tok_s"] for t in trajectories]
    turn2_speeds = [t["turn2"]["decode_tok_s"] for t in trajectories]
    ttfts = [t["turn2"]["ttft_s"] for t in trajectories]
    tool_ok = sum(1 for t in trajectories if t["called_tool_turn1"])
    deg_cnt = sum(1 for t in trajectories if t["degenerated"])

    summary = {
        "median_tok_s": round(statistics.median(speeds), 2),
        "mean_tok_s": round(statistics.mean(speeds), 2),
        "stdev_tok_s": round(statistics.stdev(speeds), 2) if len(speeds) > 1 else 0.0,
        "turn2_median_tok_s": round(statistics.median(turn2_speeds), 2),
        "median_turn2_ttft_s": round(statistics.median(ttfts), 4),
        "tool_call_rate": f"{tool_ok}/{len(trajectories)}",
        "degenerated_trajectories": deg_cnt,
        "total_output_tokens": sum(t["total_completion_tokens"] for t in trajectories),
    }
    print(
        f"[agent] SUMMARY: median={summary['median_tok_s']:.2f} tok/s "
        f"mean={summary['mean_tok_s']:.2f} sd={summary['stdev_tok_s']:.2f} "
        f"tools={summary['tool_call_rate']} deg={deg_cnt}",
        flush=True,
    )

    mem_end = get_mem_available_gib()
    payload = {
        "benchmark": "nemochonk_agent_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": args.url,
        "model": args.model,
        "reps": args.reps,
        "mem_available_gib": {"start": mem_start, "end": mem_end},
        "summary": summary,
        "trajectories": trajectories,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
