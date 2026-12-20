#!/usr/bin/env python3
"""Token agreement / KL divergence check & Extended 12 x 4,096-token Loop Gate for NemoChonk-Nano.

Token agreement / KL methodology adapted from tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark
(eval/kl.py, Apache-2.0, credited per INBOX.md 2026-12-18).

Modes:
  gen_ref      --base-url URL --out ref_tokens.json
  score_vllm   --base-url URL --tokens ref_tokens.json --out scores.json
  score_hibana --tokens ref_tokens.json --out scores.json [--decode-tf]
  cmp          --ref ref_scores.json --cand cand_scores.json
  loops        --base-url URL --out loops.json --tag TAG --seed-base 5000 --workers 4
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import os
import sys
import time
import urllib.request
from typing import Any

MODEL_NAME = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
REC_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}

# 12 diverse fixed prompts for greedy reference token generation (~3,000 generated token positions)
KL_PROMPTS = [
    "Prove that there are infinitely many prime numbers congruent to 3 modulo 4.",
    "Write a Python implementation of Dijkstra's shortest path algorithm using heapq with clear edge-case handling.",
    "Explain how Write-Ahead Logging (WAL) and ARIES crash recovery work in relational databases.",
    "Compute the eigenvalues and eigenvectors of the 2x2 matrix [[4, 2], [1, 3]] step by step.",
    "Write a PostgreSQL query using window functions to compute a 7-day rolling average revenue per customer segment.",
    "Compare Raft and Paxos consensus protocols across leader election, log replication, and membership changes.",
    "Explain why Python's GIL limits CPU-bound multithreading and how free-threaded Python addresses it.",
    "Return a valid JSON schema describing an e-commerce order with nested line items, shipping address, and payment status.",
    "Derive the closed-form solution to the recurrence a_n = 5 a_{n-1} - 6 a_{n-2} with a_0 = 1, a_1 = 4.",
    "Debug a C++ use-after-free bug in an intrusive doubly-linked list and explain how smart pointers or arenas prevent it.",
    "Explain the physics behind Rayleigh scattering and why the sky appears blue at midday and red at sunset.",
    "Design a rate limiter supporting both token-bucket and sliding-window-counter policies across distributed API gateways.",
]

# 12 diverse prompts x 4,096 max tokens (= up to 49,152 sampled tokens) for strengthened repetition-loop detection
LOOP_PROMPTS = [
    ("lp_01_tsdb", "Write a comprehensive engineering design specification for a distributed time-series database on NVMe and S3. Cover ingestion, WAL, gorilla/delta compression, inverted indexing, retention tiering, query execution, compaction, replication, and disaster recovery."),
    ("lp_02_proxy", "Implement a production-grade Python asyncio HTTP/1.1 reverse proxy with connection pooling, active/passive health checks, circuit breakers, exponential backoff retries, graceful shutdown, and Prometheus-style metrics. Include thorough docstrings and usage examples."),
    ("lp_03_fft", "Give a complete, textbook-level mathematical derivation of the Cooley-Tukey radix-2 Fast Fourier Transform, Stockham auto-sort FFT, Bluestein's algorithm for arbitrary lengths, bit-reversal permutation, cache-oblivious variants, and floating-point error bounds."),
    ("lp_04_mvcc", "Provide an exhaustive deep dive into PostgreSQL internals: heap tuple layout, MVCC visibility rules, xmin/xmax/clog, Serializable Snapshot Isolation (SSI), SIREAD predicate locks, rw-antidependency cycles, HOT updates, autovacuum, and transaction ID wraparound."),
    ("lp_05_mpmc", "Design and implement a bounded lock-free MPMC ring buffer in C++20 with Vyukov sequence counters, cache-line padding, memory order proofs (acquire, release, acq_rel, seq_cst), backoff strategies, and a complete stress-test harness."),
    ("lp_06_ssa", "Write an in-depth tutorial on SSA-based optimizing compilers: CFG dominance trees, Lengauer-Tarjan dominators, dominance frontiers, Cytron phi insertion, sparse conditional constant propagation, global value numbering, loop-invariant code motion, and phi deconstruction."),
    ("lp_07_tcp", "Compare TCP Reno, Cubic, BBRv1, BBRv2, and BBRv3 congestion control in thorough technical detail: cwnd evolution, BDP estimation, pacing gain cycling, RTT probing, loss/ECN response, bufferbloat mitigation, and inter-flow fairness."),
    ("lp_08_k8s", "Write a detailed security architecture and threat model for a multi-tenant Kubernetes platform executing untrusted code. Cover kernel namespaces, seccomp/AppArmor, gVisor vs Firecracker microVMs, eBPF CNI policies, SPIFFE/SPIRE identity, KMS envelope encryption, and SLSA attestation."),
    ("lp_09_gpu", "Explain modern NVIDIA GPU architecture and high-performance CUDA kernel engineering in full detail: SM warp scheduling, tensor core MMA pipelines, async TMA/cp.async double buffering, shared-memory bank conflicts, register spilling, occupancy vs ILP trade-offs, and roofline modeling."),
    ("lp_10_raft", "Write a complete, detailed walkthrough and clean Go implementation sketch of a production Raft consensus library: persistent log storage, AppendEntries/RequestVote RPCs, log compaction via snapshots, PreVote, linearizable ReadIndex, and joint-consensus membership changes."),
    ("lp_11_sqlopt", "Explain cost-based SQL query optimization from first principles: logical equivalence rules, join-order enumeration (System R DP vs Cascades top-down), cardinality estimation with histograms and sketches, physical operator selection, and adaptive query execution."),
    ("lp_12_crypto", "Give a rigorous technical explanation of TLS 1.3 handshake cryptography: X25519 ECDHE key exchange, HKDF key schedule, AEAD ciphers (AES-GCM and ChaCha20-Poly1305), 0-RTT replay risks, certificate transparency, and post-quantum hybrid ML-KEM integration."),
]


def http_post(url: str, payload: dict, timeout: int = 600) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} {e.reason}: {body[:400]}") from e


def detect_loop_strict(text: str) -> dict:
    words = text.split()
    max12 = 0
    top12_phrase = ""
    if len(words) >= 24:
        counts = collections.Counter(tuple(words[i:i + 12]) for i in range(len(words) - 11))
        if counts:
            top_tup, max12 = counts.most_common(1)[0]
            top12_phrase = " ".join(top_tup)
    tail = text[-1200:]
    tail_rep = 0
    tail_phrase = ""
    for L in (40, 60, 100, 200):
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


def mode_gen_ref(base_url: str, out_path: str):
    def one(p: str) -> dict:
        r = http_post(f"{base_url}/v1/chat/completions", {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": p}],
            "temperature": 0.0,
            "max_tokens": 256,
            "reasoning_effort": "low",
            "return_token_ids": True,
        })
        return {
            "prompt": p,
            "prompt_ids": r["prompt_token_ids"],
            "out_ids": r["choices"][0]["token_ids"],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        seqs = list(ex.map(one, KL_PROMPTS))
    with open(out_path, "w") as f:
        json.dump(seqs, f)
    tot = sum(len(s["out_ids"]) for s in seqs)
    print(f"gen_ref: {len(seqs)} sequences, {tot} generated tokens -> {out_path}", flush=True)


def mode_score_vllm(base_url: str, tokens_path: str, out_path: str):
    seqs = json.load(open(tokens_path))

    def score_one(s: dict) -> list[dict[str, float]]:
        ids = s["prompt_ids"] + s["out_ids"]
        r = http_post(f"{base_url}/v1/completions", {
            "model": MODEL_NAME,
            "prompt": ids,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": 20,
        })
        pl = r["choices"][0]["prompt_logprobs"]
        n0 = len(s["prompt_ids"])
        # Position i holds distribution predicting ids[i]; keep generated region [n0..len(ids)-1]
        return [{str(int(k)): float(v["logprob"]) for k, v in pl[i].items()} for i in range(n0, len(ids))]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        out = list(ex.map(score_one, seqs))
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"score_vllm: {len(out)} sequences, {sum(len(x) for x in out)} positions -> {out_path}", flush=True)


def mode_score_hibana(tokens_path: str, out_path: str, decode_tf: bool):
    """Score exact same reference token sequences through Hibana in prefill OR step-by-step decode teacher forcing."""
    import torch
    from hibana import target
    from hibana.engine.executor import Executor

    seqs = json.load(open(tokens_path))
    t = target.get("nemochonk")
    snap = t.snapshot_dir()
    model = target.load_model(t, snap, device="cuda")

    ex = Executor(model, num_pages=16384, num_slots=16, max_batch=4, max_context=8192)
    out_prefill = []
    out_decode = []

    with torch.inference_mode():
        for idx, s in enumerate(seqs):
            p_ids = s["prompt_ids"]
            g_ids = s["out_ids"]
            full_ids = p_ids + g_ids
            n0 = len(p_ids)

            # 1. Prefill teacher forcing over full_ids (matches vLLM prompt_logprobs directly)
            from hibana.engine.context import ForwardContext
            from hibana.model.nemochonk.extras import NemochonkSideInputs
            tok_t = torch.tensor(full_ids, dtype=torch.int64, device="cuda")
            pages = ex.kv_pool.alloc(len(full_ids))
            slot = ex.state_pool.alloc()
            ctx = ForwardContext(
                mode="prefill", kv_pool=ex.kv_pool, state_pool=ex.state_pool,
                positions=torch.arange(len(full_ids), dtype=torch.int64, device="cuda"),
                pages=pages, seq_len=len(full_ids),
                cu_seqlens=torch.tensor([0, len(full_ids)], dtype=torch.int32, device="cuda"),
                seq_slots=torch.tensor([slot], dtype=torch.int32, device="cuda"),
                seq_prefix_lens=[0], seq_lens=[len(full_ids)],
                extras=NemochonkSideInputs(dsa_seqs=[(0, len(full_ids), pages)]),
            )
            norm = model.forward(tok_t, ctx)["norm"]
            # Logits at position (i - 1) predict full_ids[i] for i in [n0 .. len(full_ids)-1]
            logits = model.logits(norm[n0 - 1 : len(full_ids) - 1]).float()
            lprobs = torch.log_softmax(logits, dim=-1)
            topv, topi = torch.topk(lprobs, 20, dim=-1)
            seq_pf = []
            for j in range(len(g_ids)):
                tid = g_ids[j]
                d = {str(int(topi[j, r].item())): float(topv[j, r].item()) for r in range(20)}
                if str(tid) not in d:
                    d[str(tid)] = float(lprobs[j, tid].item())
                seq_pf.append(d)
            out_prefill.append(seq_pf)
            ex.kv_pool.free(pages)
            ex.state_pool.free(slot)

            # 2. Decode-step teacher forcing (exercises exact M=1 decode kernels!)
            if decode_tf:
                slot = ex.state_pool.alloc()
                p_pages = ex.kv_pool.alloc(n0)
                ctx_p = ForwardContext(
                    mode="prefill", kv_pool=ex.kv_pool, state_pool=ex.state_pool,
                    positions=torch.arange(n0, dtype=torch.int64, device="cuda"),
                    pages=p_pages, seq_len=n0,
                    cu_seqlens=torch.tensor([0, n0], dtype=torch.int32, device="cuda"),
                    seq_slots=torch.tensor([slot], dtype=torch.int32, device="cuda"),
                    seq_prefix_lens=[0], seq_lens=[n0],
                    extras=NemochonkSideInputs(dsa_seqs=[(0, n0, p_pages)]),
                )
                norm_p = model.forward(torch.tensor(p_ids, dtype=torch.int64, device="cuda"), ctx_p)["norm"]
                all_pages = [p_pages]
                seq_dc = []
                # First generated token predicted by last prompt position
                lp0 = torch.log_softmax(model.logits(norm_p[-1:]).float(), dim=-1)[0]
                tv, ti = torch.topk(lp0, 20)
                d0 = {str(int(ti[r].item())): float(tv[r].item()) for r in range(20)}
                if str(g_ids[0]) not in d0:
                    d0[str(g_ids[0])] = float(lp0[g_ids[0]].item())
                seq_dc.append(d0)
                cur_pages = p_pages
                for j in range(len(g_ids) - 1):
                    pg = ex.kv_pool.alloc(1)
                    all_pages.append(pg)
                    cur_pages = torch.cat([cur_pages, pg])
                    pos = n0 + j
                    ctx_d = ForwardContext(
                        mode="decode", kv_pool=ex.kv_pool, state_pool=ex.state_pool,
                        positions=torch.tensor([pos], dtype=torch.int64, device="cuda"),
                        pages=pg, out_pages=pg, seq_len=1,
                        cu_seqlens=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
                        seq_slots=torch.tensor([slot], dtype=torch.int32, device="cuda"),
                        slots=torch.tensor([slot], dtype=torch.int32, device="cuda"),
                        seq_prefix_lens=[pos], seq_lens=[1],
                        extras=NemochonkSideInputs(dsa_seqs=[(pos, 1, cur_pages)]),
                    )
                    nd = model.forward(torch.tensor([g_ids[j]], dtype=torch.int64, device="cuda"), ctx_d)["norm"]
                    lp = torch.log_softmax(model.logits(nd).float(), dim=-1)[0]
                    tv, ti = torch.topk(lp, 20)
                    dj = {str(int(ti[r].item())): float(tv[r].item()) for r in range(20)}
                    nxt = g_ids[j + 1]
                    if str(nxt) not in dj:
                        dj[str(nxt)] = float(lp[nxt].item())
                    seq_dc.append(dj)
                out_decode.append(seq_dc)
                for pg in all_pages:
                    ex.kv_pool.free(pg)
                ex.state_pool.free(slot)
            print(f"  score_hibana seq {idx+1}/{len(seqs)} done ({len(g_ids)} pos)", flush=True)

    with open(out_path, "w") as f:
        json.dump(out_prefill, f)
    print(f"score_hibana (prefill): {sum(len(x) for x in out_prefill)} positions -> {out_path}", flush=True)
    if decode_tf:
        dec_path = out_path.replace(".json", "_decode.json")
        with open(dec_path, "w") as f:
            json.dump(out_decode, f)
        print(f"score_hibana (decode):  {sum(len(x) for x in out_decode)} positions -> {dec_path}", flush=True)


def cmp_scores(ref_path: str, cand_path: str) -> dict:
    """Identical top-20 renormalized KL & top-1 agreement formula as tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark eval/kl.py."""
    A = json.load(open(ref_path))
    B = json.load(open(cand_path))
    n = agree = 0
    kl_sum = 0.0
    kls = []
    for sa, sb in zip(A, B):
        for da, db in zip(sa, sb):
            pa = {k: float(v) for k, v in da.items()}
            pb = {k: float(v) for k, v in db.items()}
            za = math.log(sum(math.exp(v) for v in pa.values()))
            zb = math.log(sum(math.exp(v) for v in pb.values()))
            floor_b = min(pb.values())
            kl = 0.0
            for t, lp in pa.items():
                p = math.exp(lp - za)
                kl += p * ((lp - za) - (pb.get(t, floor_b) - zb))
            kl = max(kl, 0.0)
            top_a = max(pa, key=pa.get)
            top_b = max(pb, key=pb.get)
            agree += int(top_a == top_b)
            n += 1
            kl_sum += kl
            kls.append(kl)
    kls.sort()
    res = {
        "positions": n,
        "top1_agree": round(agree / n, 4),
        "mean_kl": round(kl_sum / n, 5),
        "p99_kl": round(kls[int(0.99 * (n - 1))], 4),
        "max_kl": round(kls[-1], 4),
    }
    print(json.dumps(res), flush=True)
    return res


def mode_loops(base_url: str, out_path: str, tag: str, seed_base: int, workers: int):
    t0 = time.perf_counter()
    print(f"=== EXTENDED LOOP GATE (12 x 4,096 tok, tag={tag}, seed_base={seed_base}, workers={workers}) ===", flush=True)

    def one(idx_item):
        i, (name, prompt) = idx_item
        r = http_post(f"{base_url}/v1/chat/completions", {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": f"[LoopGate {tag}-{name}] {prompt}"}],
            "max_tokens": 4096,
            "reasoning_effort": "high",
            "seed": seed_base + i,
            **REC_SAMPLING,
        }, timeout=900)
        msg = r["choices"][0]["message"]
        tok = r.get("usage", {}).get("completion_tokens", 0)
        full = ((msg.get("reasoning_content") or msg.get("reasoning") or "") + "\n" + (msg.get("content") or "")).strip()
        lp = detect_loop_strict(full)
        ok = (not lp["looped"]) and (tok >= 800)
        return name, {"ok": ok, "tok": tok, "finish": r["choices"][0].get("finish_reason"), **lp}

    items = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for name, res in ex.map(one, enumerate(LOOP_PROMPTS)):
            items[name] = res
            print(f"  [LOOP {name}] ok={res['ok']} tok={res['tok']} looped={res['looped']} max12={res['max12']} tail={res['tail_rep']}", flush=True)

    wall = round(time.perf_counter() - t0, 2)
    passed = sum(1 for v in items.values() if v["ok"])
    loops = sum(1 for v in items.values() if v["looped"])
    tot_tok = sum(v["tok"] for v in items.values())
    summary = {"tag": tag, "seed_base": seed_base, "wall_s": wall, "passed": passed, "total": len(LOOP_PROMPTS), "loops": loops, "total_tokens": tot_tok}
    print(f"=== LOOP SUMMARY ({wall}s): {json.dumps(summary)} ===", flush=True)
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "items": items}, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen_ref", "score_vllm", "score_hibana", "cmp", "loops"])
    ap.add_argument("--base-url", default="http://127.0.0.1:8091")
    ap.add_argument("--tokens", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--ref", default="")
    ap.add_argument("--cand", default="")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--seed-base", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--decode-tf", action="store_true")
    args = ap.parse_args()

    if args.mode == "gen_ref":
        mode_gen_ref(args.base_url, args.out)
    elif args.mode == "score_vllm":
        mode_score_vllm(args.base_url, args.tokens, args.out)
    elif args.mode == "score_hibana":
        mode_score_hibana(args.tokens, args.out, args.decode_tf)
    elif args.mode == "cmp":
        cmp_scores(args.ref, args.cand)
    elif args.mode == "loops":
        mode_loops(args.base_url, args.out, args.tag, args.seed_base, args.workers)


if __name__ == "__main__":
    main()
