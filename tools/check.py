#!/usr/bin/env python3
"""Check that the running server does everything the model should.

Stdlib only: ./tools/check.py [--url http://127.0.0.1:8000] [--model NemoChonk-Nano-95B]
Exits nonzero if any check fails.
"""
import argparse
import base64
import json
import os
import struct
import sys
import time
import urllib.request
import zlib

SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}  # from the model card
TOOLS = [{"type": "function", "function": {
    "name": "create_event", "description": "Create a calendar event",
    "parameters": {"type": "object", "required": ["title", "date"], "properties": {
        "title": {"type": "string"}, "date": {"type": "string"}, "time": {"type": "string"}}}}}]


def png_data_url(w=512, h=512):
    """A PNG whose left half is red and right half is blue."""
    row = b"\x00" + b"\xff\x00\x00" * (w // 2) + b"\x00\x00\xff" * (w // 2)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(row * h)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=f"http://127.0.0.1:{os.environ.get('PORT', '8000')}")
    ap.add_argument("--model", default=os.environ.get("SERVED_MODEL_NAME", "NemoChonk-Nano-95B"))
    ap.add_argument("--long", type=int, default=0, metavar="TOKENS",
                    help="also find a fact hidden in a prompt of about this many tokens (slow when large)")
    args = ap.parse_args()
    base = args.url.rstrip("/")

    def request(messages, **kw):
        body = {"model": args.model, "messages": messages, "max_tokens": 2048, "reasoning_effort": "low", **SAMPLING, **kw}
        return urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                      {"Content-Type": "application/json"})

    def chat(messages, **kw):
        with urllib.request.urlopen(request(messages, **kw), timeout=3600) as r:
            return json.load(r)

    def ask(text, **kw):
        return chat([{"role": "user", "content": text}], **kw)["choices"][0]["message"]

    def models():
        with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
            names = [m["id"] for m in json.load(r)["data"]]
        return args.model in names, f"serving {names}"

    def reasoning(effort):
        def run():
            m = ask("What is 17*23? Reply with the number.", reasoning_effort=effort, max_tokens=4096)
            thought = m.get("reasoning_content") or m.get("reasoning") or ""
            return "391" in (m.get("content") or ""), f"{len(thought)} characters of reasoning, answer {m.get('content')!r}"
        return run

    def tool_round_trip():
        msgs = [{"role": "user", "content": "Schedule a dentist appointment on 2026-12-10 at 3pm."}]
        first = chat(msgs, tools=TOOLS, tool_choice="auto")["choices"][0]["message"]
        calls = first.get("tool_calls") or []
        if not calls or calls[0]["function"]["name"] != "create_event":
            return False, f"no create_event call: {first}"
        details = json.loads(calls[0]["function"]["arguments"])
        msgs += [{"role": "assistant", "content": first.get("content") or "", "tool_calls": calls},
                 {"role": "tool", "tool_call_id": calls[0]["id"], "content": '{"ok": true, "event_id": "evt_42"}'}]
        reply = chat(msgs, tools=TOOLS)["choices"][0]["message"].get("content") or ""
        return details.get("date") == "2026-12-10" and bool(reply.strip()), f"{details} then {reply[:80]!r}"

    def streaming():
        text, chunks = "", 0
        req = request([{"role": "user", "content": "Count from 1 to 5."}], stream=True)
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                if line.startswith(b"data: {"):
                    chunks += 1
                    for c in json.loads(line[6:])["choices"]:
                        text += c["delta"].get("content") or ""
        return chunks > 1 and all(n in text for n in "12345"), f"{chunks} chunks, {text[:60]!r}"

    def image():
        m = chat([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": png_data_url()}},
            {"type": "text", "text": "Which color is the left half and which is the right half?"}]}])["choices"][0]["message"]
        text = (m.get("content") or "").lower()
        # The published model itself calls this red "orange" about once in 15 tries.
        return ("red" in text or "orange" in text) and "blue" in text, repr(text[:100])

    def needle(tokens):
        def run():
            lines = [f"Entry {i}: rack {i % 97} reported normal temperature and normal load." for i in range(tokens // 14)]
            lines.insert(len(lines) // 2, "Entry X: the maintenance passphrase is cobalt-heron-4182.")
            t0 = time.time()
            r = chat([{"role": "user", "content": "\n".join(lines) + "\n\nWhat is the maintenance passphrase?"}])
            return ("cobalt-heron-4182" in (r["choices"][0]["message"].get("content") or ""),
                    f"{r['usage']['prompt_tokens']:,} prompt tokens in {time.time() - t0:.0f} s")
        return run

    checks = [("model name", models), ("reasoning low", reasoning("low")), ("reasoning high", reasoning("high")),
              ("reasoning max", reasoning("max")), ("tool call and result", tool_round_trip), ("streaming", streaming),
              ("image input", image), ("long prompt", needle(32000))]
    if args.long:
        checks.append(("very long prompt", needle(args.long)))
    failed = 0
    for name, fn in checks:
        try:
            ok, detail = fn()
        except Exception as e:  # report it and keep checking
            ok, detail = False, repr(e)
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}", flush=True)
    print(f"\n{len(checks) - failed} of {len(checks)} checks passed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
