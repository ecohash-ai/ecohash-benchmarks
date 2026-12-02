#!/usr/bin/env python3
"""Local-HTTP load test for an OpenAI-compatible server. Stdlib only.

Fixed-length outputs (ignore_eos), unique random prompts (no prefix-cache hits),
streaming so TTFT is observable. Not a quality benchmark.
"""
import argparse, http.client, json, random, statistics, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--model", default="")
ap.add_argument("--out", default="bench-results.json")
ap.add_argument("--concurrency", default="1,4,16,64")
ap.add_argument("--inputs", default="1024,8192")
ap.add_argument("--max-tokens", type=int, default=256)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--seed", type=int, default=20261201)
ap.add_argument("--words-per-token", type=float, default=0.0, help="0 = calibrate")
args = ap.parse_args()

WORDS = ("alpha river stone window copper lantern meadow harbor signal velvet orbit "
         "timber marble falcon ember quartz cedar anchor prism thistle garnet willow "
         "summit canyon beacon cobalt saffron tundra walnut zephyr").split()


def get(path):
    c = http.client.HTTPConnection(args.host, args.port, timeout=30)
    c.request("GET", path)
    r = c.getresponse()
    return r.status, r.read().decode()


def smi():
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    rows = []
    for line in r.stdout.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        try:
            rows.append({"gpu": int(p[0]), "mem_used_mib": float(p[1]), "mem_total_mib": float(p[2]),
                         "util": float(p[3]), "power_w": float(p[4])})
        except Exception:
            pass
    return rows


def prompt_words(rng, n):
    body = " ".join(rng.choice(WORDS) for _ in range(n))
    return f"Request {rng.randrange(10**9)}. Continue this word list in the same style, never stopping: {body}"


def one(prompt, max_tokens):
    payload = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0, "stream": True,
               "stream_options": {"include_usage": True}, "ignore_eos": True}
    body = json.dumps(payload)
    t0 = time.perf_counter()
    rec = {"ok": False}
    try:
        c = http.client.HTTPConnection(args.host, args.port, timeout=900)
        c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            rec["error"] = f"http {r.status}: {r.read()[:300]!r}"
            return rec
        ttft = None
        usage = None
        chunks = 0
        for raw in r:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            try:
                j = json.loads(data)
            except Exception:
                continue
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    chunks += 1
                    if ttft is None:
                        ttft = time.perf_counter() - t0
        t1 = time.perf_counter()
        rec.update(ok=bool(usage and ttft is not None), ttft=ttft, e2e=t1 - t0, chunks=chunks,
                   prompt_tokens=(usage or {}).get("prompt_tokens"),
                   completion_tokens=(usage or {}).get("completion_tokens"))
        if not rec["ok"]:
            rec["error"] = "no usage or no content"
    except Exception as ex:
        rec["error"] = repr(ex)[:300]
    return rec


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * p
    lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo)


def run_profile(rng, n_words, conc, n_requests, max_tokens):
    prompts = [prompt_words(rng, n_words) for _ in range(n_requests)]
    recs, lock, idx = [], threading.Lock(), [0]
    mem_peak, power, stop = {}, [], threading.Event()

    def sampler():
        while not stop.is_set():
            rows = smi()
            for g in rows:
                mem_peak[g["gpu"]] = max(mem_peak.get(g["gpu"], 0), g["mem_used_mib"])
            if rows:
                power.append(sum(g["power_w"] for g in rows))
            stop.wait(1)

    def worker():
        while True:
            with lock:
                i = idx[0]
                idx[0] += 1
            if i >= len(prompts):
                return
            r = one(prompts[i], max_tokens)
            with lock:
                recs.append(r)

    st = threading.Thread(target=sampler, daemon=True)
    st.start()
    t0 = time.perf_counter()
    ths = [threading.Thread(target=worker) for _ in range(conc)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    dur = time.perf_counter() - t0
    stop.set()
    st.join(timeout=3)
    ok = [r for r in recs if r.get("ok")]
    out_tok = sum(r["completion_tokens"] or 0 for r in ok)
    in_tok = sum(r["prompt_tokens"] or 0 for r in ok)
    res = {"concurrency": conc, "requests": len(recs), "ok": len(ok), "duration_s": round(dur, 3),
           "errors": [r.get("error") for r in recs if not r.get("ok")][:3]}
    if ok:
        dec = [(r["completion_tokens"] - 1) / (r["e2e"] - r["ttft"]) for r in ok
               if r["completion_tokens"] and r["e2e"] > r["ttft"]]
        res.update(
            prompt_tokens_mean=round(in_tok / len(ok), 1),
            completion_tokens_mean=round(out_tok / len(ok), 1),
            output_tps_aggregate=round(out_tok / dur, 2),
            input_tps_aggregate=round(in_tok / dur, 2),
            per_stream_decode_tps_p50=round(pct(dec, 0.5), 2) if dec else None,
            ttft_ms_p50=round(pct([r["ttft"] for r in ok], 0.5) * 1000, 1),
            ttft_ms_p95=round(pct([r["ttft"] for r in ok], 0.95) * 1000, 1),
            e2e_s_p50=round(pct([r["e2e"] for r in ok], 0.5), 3),
            e2e_s_p95=round(pct([r["e2e"] for r in ok], 0.95), 3),
            gpu_mem_peak_mib=mem_peak,
            power_w_mean_all_gpus=round(statistics.mean(power), 1) if power else None,
        )
    return res


def main():
    st, body = get("/v1/models")
    models = json.loads(body)
    if not args.model:
        args.model = models["data"][0]["id"]
    results = {"model": args.model, "models_endpoint": models, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "gpu_idle_after_load": smi(), "max_tokens": args.max_tokens, "seed": args.seed, "profiles": []}
    rng = random.Random(args.seed)
    # calibrate words -> tokens
    wpt = args.words_per_token
    if not wpt:
        r = one(prompt_words(rng, 600), 8)
        if not r.get("ok"):
            print("calibration failed", r, file=sys.stderr)
            sys.exit(2)
        wpt = 600 / max(r["prompt_tokens"] - 30, 1)
    results["words_per_token"] = wpt
    print("model", args.model, "words/token", round(wpt, 3), flush=True)
    for target in [int(x) for x in args.inputs.split(",")]:
        n_words = max(8, int((target - 30) * wpt))
        for conc in [int(x) for x in args.concurrency.split(",")]:
            run_profile(rng, n_words, conc, min(conc, 8), 32)  # warmup
            n_req = max(8, conc * 2)
            rounds = []
            for _ in range(args.rounds):
                rounds.append(run_profile(rng, n_words, conc, n_req, args.max_tokens))
            good = [x for x in rounds if x.get("output_tps_aggregate")]
            summary = {"input_target": target, "concurrency": conc, "rounds": rounds}
            if good:
                summary["output_tps_aggregate_median"] = statistics.median(x["output_tps_aggregate"] for x in good)
                summary["ttft_ms_p50_median"] = statistics.median(x["ttft_ms_p50"] for x in good)
                summary["per_stream_decode_tps_median"] = statistics.median(
                    x["per_stream_decode_tps_p50"] for x in good if x["per_stream_decode_tps_p50"])
                summary["ok"] = sum(x["ok"] for x in rounds)
                summary["requests"] = sum(x["requests"] for x in rounds)
            results["profiles"].append(summary)
            print(json.dumps({k: v for k, v in summary.items() if k != "rounds"}), flush=True)
            json.dump(results, open(args.out, "w"), indent=1)
    results["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(results, open(args.out, "w"), indent=1)
    print("DONE", flush=True)


main()
