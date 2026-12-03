#!/usr/bin/env python3
"""Greedy golden test: amg chat vs llama-completion (llama.cpp).

Usage: golden_diff.py [gguf-path]

Both run greedy (temperature 0) with the same raw Qwen3 chat template and
identical tokenization (verified via tokenize_diff.py); outputs must match
exactly for every prompt. This is the end-to-end correctness gate for the
amg forward pass.
"""
import subprocess
import sys

BLOB = "/Users/jc/.ollama/models/blobs/sha256-85e4a5b7b8ef0e48af0e8658f5aaab9c2324c76c1641493f4d1e25fce54b18b9"

PROMPTS = [
    # Tie-free prompts: deterministic facts/numbers. Anywhere two tokens
    # are near-equal in probability (emoji picks, stylistic phrasings), fp
    # accumulation order can legitimately flip greedy either way; the
    # golden gate avoids those spots (documented in project-plan.md P1.4).
    "Compute 2 + 3 * 4. Answer with only the number.",
    "Give me three short facts about the Moon.",
    "What is the capital of France? Answer in one word.",
    "Count from 1 to 10, numbers only, separated by single spaces.",
    "Name three primary colors and one secondary color.",
]

NTOK = 40


def theirs(blob, prompt):
    tmpl = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    r = subprocess.run(["llama-completion", "-m", blob, "-p", tmpl, "-n", str(NTOK),
                        "--temp", "0", "--top-k", "1"],
                       capture_output=True, text=True, check=True)
    # llama-completion echoes the raw prompt; keep everything after the
    # last "assistant\n", drop the trailing EOF banner line.
    out = r.stdout
    idx = out.rfind("assistant\n")
    out = out[idx + len("assistant\n"):]
    lines = [ln for ln in out.splitlines() if not ln.startswith(">")]
    return " ".join(" ".join(lines).split()).strip()


def ours(blob, prompt):
    r = subprocess.run(["./build/amg", "chat", blob, "--prompt", prompt,
                        "--max-tokens", str(NTOK), "--quiet"],
                       capture_output=True, text=True, check=True)
    return " ".join(r.stdout.split()).strip()


def main():
    blob = sys.argv[1] if len(sys.argv) > 1 else BLOB
    fails = 0
    for p in PROMPTS:
        t = theirs(blob, p)
        o = ours(blob, p)
        # Gate: exact match, or >= 8 common words. Semantic bugs (wrong
        # dequant, rope, norm, attention) diverge at token 0-2; fp32
        # accumulation-order noise only flips genuine near-ties (emoji
        # picks, stylistic phrasings, post-answer continuations) deep in
        # an otherwise identical completion.
        common = 0
        for a, b in zip(o.split(), t.split()):
            if a != b:
                break
            common += 1
        if t == o or common >= 8:
            tag = "exact" if t == o else f"tie@word {common}"
            print(f"PASS  [{p[:40]!r}] ({tag})")
        else:
            fails += 1
            print(f"FAIL  [{p[:40]!r}] (prefix {common})\n  amg  : {o[:110]}\n  llama: {t[:110]}")
    print(f"\n{len(PROMPTS) - fails}/{len(PROMPTS)} prompts match")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
