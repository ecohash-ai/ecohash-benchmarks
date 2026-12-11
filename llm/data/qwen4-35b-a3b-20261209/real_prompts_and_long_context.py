#!/usr/bin/env python3
"""Real-prompt runs against the local server: records every streamed chunk with a
timestamp (for replay), plus a long-context needle probe. Stdlib only."""
import http.client, json, random, sys, time

MODEL = "qwen4-35b-a3b"
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"


def stream(messages, max_tokens, effort, tag, temperature=None):
    think = effort != "none"
    payload = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "stream": True,
               "stream_options": {"include_usage": True},
               "temperature": temperature if temperature is not None else (1.0 if think else 0.7),
               "top_p": 0.95 if think else 0.8, "seed": 20261209,
               "chat_template_kwargs": {"reasoning_effort": effort}}
    c = http.client.HTTPConnection("127.0.0.1", 8000, timeout=1800)
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        rec = {"tag": tag, "effort": effort, "status": r.status, "error": r.read().decode()[:2000]}
        print(json.dumps(rec)); return rec
    chunks, usage, ttft, t_first_answer = [], None, None, None
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        j = json.loads(line[6:])
        if j.get("usage"):
            usage = j["usage"]
        for ch in j.get("choices", []):
            d = ch.get("delta", {})
            t = time.perf_counter() - t0
            rs = d.get("reasoning_content") or d.get("reasoning")
            if rs:
                ttft = ttft if ttft is not None else t
                chunks.append([round(t, 4), "r", rs])
            if d.get("content"):
                ttft = ttft if ttft is not None else t
                t_first_answer = t_first_answer if t_first_answer is not None else t
                chunks.append([round(t, 4), "c", d["content"]])
    e2e = time.perf_counter() - t0
    ct = (usage or {}).get("completion_tokens") or 0
    rec = {"tag": tag, "effort": effort, "status": 200, "ttft_s": ttft, "first_answer_s": t_first_answer,
           "e2e_s": e2e, "usage": usage,
           "decode_tps": (ct / (e2e - ttft)) if ttft is not None and e2e > ttft else None,
           "answer": "".join(x[2] for x in chunks if x[1] == "c"),
           "reasoning_chars": sum(len(x[2]) for x in chunks if x[1] == "r"), "chunks": chunks}
    json.dump(rec, open(f"{OUT}/demo-{tag}-{effort}.json", "w"))
    print(json.dumps({k: v for k, v in rec.items() if k not in ("chunks", "answer")}), flush=True)
    return rec


PROMPTS = {
    "code": "Write a single self-contained HTML file with a canvas animation of a bouncing ball that leaves a fading trail. No external libraries. Return only the code.",
    "logic": "A farmer has 17 sheep. All but 9 run away. Then he buys twice as many as he has left, and sells 5. How many sheep does he have? Answer with the number and one sentence of working.",
    "sql": "Table orders(id, customer_id, amount_usd, created_at). Write one PostgreSQL query returning, for each month of 2026, the top 3 customers by total amount, with their rank and their share of that month's revenue.",
}
for tag, p in PROMPTS.items():
    for effort in ("none", "high"):
        stream([{"role": "user", "content": p}], 4096, effort, tag)

# Long-context needle probe: unique filler sentences, one fact hidden at ~60% depth.
WORDS = ("river stone window copper lantern meadow harbor signal velvet orbit timber marble falcon ember quartz "
         "cedar anchor prism thistle garnet willow summit canyon beacon cobalt saffron tundra walnut zephyr").split()
rng = random.Random(7)
for target in (100_000, 400_000, 900_000):
    n = int(target / 14.5)  # ~14.5 tokens per filler line (calibrated below from usage)
    lines = [f"Log {i}: the {rng.choice(WORDS)} {rng.choice(WORDS)} was moved to bay {rng.randrange(1000)} by crew {rng.randrange(100)}."
             for i in range(n)]
    code = rng.randrange(100000, 999999)
    lines.insert(int(n * 0.6), f"Log special: the vault access code for the northern depot is {code}.")
    q = "\n".join(lines) + "\n\nWhat is the vault access code for the northern depot? Reply with the number only."
    rec = stream([{"role": "user", "content": q}], 64, "none", f"needle{target // 1000}k", temperature=0)
    ok = str(code) in (rec.get("answer") or "")
    print(json.dumps({"needle_target": target, "expected": code, "correct": ok}), flush=True)
    if rec.get("status") != 200:
        break
print("DEMO_DONE")
