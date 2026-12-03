#!/usr/bin/env python3
"""Capture an Ollama batch-1 baseline into a JSON artifact.

Usage: ollama_baseline.py <model> [out_json_path]

Sends a fixed ~128-token prompt, generates 128 tokens (temperature 0,
seed 42, num_ctx 4096), and records prompt/decode rates from the
server's own counters. Load time is excluded from the token rates.

Requires the Ollama server running on localhost:11434.
"""
import json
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


def main():
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    model = sys.argv[1]
    safe = model.replace("/", "_").replace(":", "_")
    out_path = sys.argv[2] if len(sys.argv) > 2 else f"bench/results/ollama_{safe}.json"

    body = json.dumps({
        "model": model,
        "prompt": PROMPT,
        "stream": False,
        "options": {
            "num_predict": 128,
            "temperature": 0.0,
            "seed": 42,
            "num_ctx": 4096,
        },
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

    rec = {
        "model": model,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "engine": "ollama",
        "prompt_tokens": resp.get("prompt_eval_count"),
        "pp_tok_s": rate(resp.get("prompt_eval_count"), resp.get("prompt_eval_duration")),
        "generated_tokens": resp.get("eval_count"),
        "tg_tok_s": rate(resp.get("eval_count"), resp.get("eval_duration")),
        "load_s": resp.get("load_duration", 0) / 1e9 if resp.get("load_duration") else 0.0,
        "wall_s": wall_s,
        "options": {"num_predict": 128, "temperature": 0.0, "seed": 42, "num_ctx": 4096},
    }
    with open(out_path, "w") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
    print(f"{model}: pp {rec['pp_tok_s'] or 0:.1f} tok/s | "
          f"tg {rec['tg_tok_s'] or 0:.1f} tok/s "
          f"({rec['generated_tokens']} tokens, load {rec['load_s']:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
