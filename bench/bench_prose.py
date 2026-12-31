#!/usr/bin/env python3
"""Prose speed: essays, stories, letters and explanations, one at a time, at the model card's sampling settings.
bench_prose.py OUT.json [full|quick|heldout] [--url http://127.0.0.1:8000] [--model NemoChonk-Nano-95B]
full: 10 answers written to the end (up to 6,000 tokens). quick: the first 640 tokens of 8. heldout: 4 other prompts.
tps = all output tokens after the first / all time after the first token. Tokens are the server's own count."""
import json, statistics as st, sys, time, urllib.request
O = dict(zip(sys.argv[1:], sys.argv[2:]))
U, M = O.get("--url", "http://127.0.0.1:8000"), O.get("--model", "NemoChonk-Nano-95B")
P = ["Write a reflective essay of about 600 words about how the ocean changes a coastal town over the four seasons, with specific details about work, weather, food and festivals.",
 "Write the opening of a short story (about 600 words) about a lighthouse keeper who finds an unfamiliar boat anchored in the harbor one foggy morning. End on a decision the keeper must make.",
 "Explain photosynthesis to a curious 12-year-old in about 600 words. Use a kitchen garden as the main example and gently correct the idea that plants eat soil.",
 "Write a persuasive letter (about 500 words) to a city mayor arguing for converting an abandoned rail yard into a public park. Mention cost, health, wildlife and neighborhood identity.",
 "Write a graduation speech (about 600 words) for a small-town high school class. Speak warmly about leaving home, staying connected, and learning to ask for help.",
 "Write a book review (about 550 words) of an imaginary novel called 'The Salt Meridian', about three siblings who inherit a bankrupt ferry company.",
 "Write a short story (about 600 words) about a retired baker who takes in a young apprentice who cannot taste sweetness.",
 "Explain in about 600 words how a river delta forms, why deltas are fertile, and why they are vulnerable to sea-level rise. Use the Mississippi delta as the main example.",
 "Write a thoughtful essay (about 600 words) on why modern cities are so rarely silent, and what people lose when there is no quiet.",
 "Write a warm letter of about 500 words from a grandmother to her grandson who is leaving home for the first time."]
HELD = ["Write a short story (about 600 words) about two strangers sharing a night train compartment who discover they are traveling to the same small town for opposite reasons.",
 "Explain in about 600 words how vaccines train the immune system, using the analogy of a fire drill, and address two common misunderstandings calmly.",
 "Write a travel piece (about 600 words) about arriving in a mountain village on market day during the first snow.",
 "Write an obituary (about 450 words) for a beloved school bus driver, mixing humor and tenderness."]
def stats():
    try: return json.load(urllib.request.urlopen(U + "/get_server_info", timeout=10)).get("spec_stats") or {}
    except Exception: return {}
def one(q, n, seed):
    b = {"model": M, "messages": [{"role": "user", "content": q}], "max_tokens": n, "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "seed": seed, "stream": True, "stream_options": {"include_usage": True}}
    r = urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900); t = []; x = {"thinking": "", "answer": ""}; use = fin = None
    for l in r:
        if not l.startswith(b"data: ") or b"[DONE]" in l: continue
        d = json.loads(l[6:]); use = d.get("usage") or use
        for c in d.get("choices") or []:
            fin = c.get("finish_reason") or fin; e = c.get("delta") or {}
            for k, key in (("thinking", "reasoning_content"), ("answer", "content")):
                if e.get(key): t.append(time.time()); x[k] += e[key]
    return {"tokens": use["completion_tokens"], "seconds": t[-1] - t[0], "tps": round((use["completion_tokens"] - 1) / (t[-1] - t[0]), 1), "finish": fin, **x}
if __name__ == "__main__":
    mode = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2][:2] != "--" else "full"; qs, n = {"quick": (P[:8], 640), "full": (P, 6000), "heldout": (HELD, 640)}[mode]
    one("Write a short paragraph about autumn leaves.", 96, 1); a = stats(); runs = []
    for i, q in enumerate(qs): o = one(q, n, 7000 + i); runs.append(o); print(f"  {o['tps']:6.1f} tok/s  {o['tokens']:5d} tokens  {o['finish']:6s}  {q[:60]}", flush=True)
    b = stats(); r = (b.get("rounds") or 0) - (a.get("rounds") or 0)
    s = {"mode": mode, "tps": round(sum(o["tokens"] - 1 for o in runs) / sum(o["seconds"] for o in runs), 2), "median_tps": st.median(o["tps"] for o in runs), "words_per_step": round((b["emitted"] - a["emitted"]) / r, 3) if r else None, "finished": f"{sum(o['finish'] == 'stop' for o in runs)}/{len(runs)}"}
    json.dump({**s, "runs": runs}, open(sys.argv[1], "w"), indent=1); print("PROSE", json.dumps(s))
