#!/usr/bin/env python3
"""Capture Ollama batch-1 baselines into a JSON artifact.

Usage: ollama_baseline.py <model> [--runs N] [out_json_path]

Runs N generations of a fixed ~128-token prompt (num_predict 128,
temperature 0, seed 42, num_ctx 4096) against the local Ollama server,
averages the server-reported token rates, and writes a JSON artifact in
bench/results/. Load time is excluded from the rates. Ollama caches
repeated prompts, so prompt-eval averaging only includes runs where the
server actually re-evaluated the prompt; decode (tg) averaging uses
every run.

Requires the Ollama server running on localhost:11434.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request
from datetime import datetime, timezone

# Fixed ~128-token prompt for reproducible prompt-eval (pp) numbers.
PROMPT = (
    "The history of computing begins with mechanical calculators like the "
    "abacus and Babbage's difference engine, then advances through "
    "electromechanical relays, vacuum tubes, transistors, and integrated "
    "circuits. Each generation brought dramatic improvements in speed, "
    "reliability, and cost. Microprocessors made computers personal, "
    "networks connected them worldwide, and modern accelerators now run "
    "neural networks with billions of parameters. Summarize the key "
    "turning points in this history and describe what you believe the "
    "next major shift in computing will be, explaining your reasoning in "
    "detail."
)

OPTIONS = {"num_predict": 128, "temperature": 0.0, "seed": 42, "num_ctx": 4096}


def run_once(model, nonce):
    # A per-run nonce PREFIX forces a genuine cold prefill: a suffix nonce
    # still leaves a long shared prefix that Ollama caches. Leading with
    # the unique part defeats prefix caching on every run.
    prompt = (f"[Timing reference {int(time.time())} run {nonce}.] " + PROMPT)
    body = json.dumps({
        "model": model, "prompt": prompt, "stream": False, "options": OPTIONS,
    }).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/generate", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        resp = json.load(r)
    wall_s = time.time() - t0

    def rate(count, duration_ns):
        if not count or not duration_ns:
            return None
        return count / (duration_ns / 1e9)

    return {
        "prompt_tokens": resp.get("prompt_eval_count"),
        "pp_tok_s": rate(resp.get("prompt_eval_count"), resp.get("prompt_eval_duration")),
        "generated_tokens": resp.get("eval_count"),
        "tg_tok_s": rate(resp.get("eval_count"), resp.get("eval_duration")),
        "load_s": (resp.get("load_duration") or 0) / 1e9,
        "wall_s": wall_s,
    }


def mean_std(values):
    if not values:
        return None, None
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    safe = args.model.replace("/", "_").replace(":", "_")
    out_path = args.out or f"bench/results/ollama_{safe}.json"

    runs = []
    # One discarded warm-up run: first inference after load pays Metal
    # pipeline compilation and memory-residency costs that would skew
    # the first recorded run.
    run_once(args.model, "00")
    for i in range(args.runs):
        rec = run_once(args.model, f"{i + 1:02d}")
        runs.append(rec)
        print(f"  run {i + 1}/{args.runs}: "
              f"pp {rec['pp_tok_s'] or 0:7.1f} | tg {rec['tg_tok_s'] or 0:6.1f} tok/s")

    tgs = [r["tg_tok_s"] for r in runs if r["tg_tok_s"]]
    pps = [r["pp_tok_s"] for r in runs if r["pp_tok_s"] and
           r["pp_tok_s"] < 5000.0]  # guard: drop implausible cache-hit artifacts
    tg_mean, tg_std = mean_std(tgs)
    pp_mean, pp_std = mean_std(pps)

    artifact = {
        "model": args.model,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "engine": "ollama",
        "options": OPTIONS,
        "runs": runs,
        "tg_mean_tok_s": tg_mean,
        "tg_stddev": tg_std,
        "tg_runs": len(tgs),
        "pp_mean_tok_s": pp_mean,
        "pp_stddev": pp_std,
        "pp_runs": len(pps),
    }
    with open(out_path, "w") as f:
        json.dump(artifact, f, indent=2)
        f.write("\n")
    print(f"{args.model}: tg {tg_mean:.1f} ± {tg_std:.1f} tok/s "
          f"({len(tgs)} runs) | pp {pp_mean or 0:.1f} ± {pp_std or 0:.1f} "
          f"({len(pps)} valid runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
