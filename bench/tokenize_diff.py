#!/usr/bin/env python3
"""Diff amg's tokenizer against llama-tokenize (llama.cpp) ground truth.

Usage: tokenize_diff.py [gguf-path]

Runs a battery of tricky strings through `amg tokenize --json` and
llama.cpp's llama-tokenize, printing PASS or the first divergence. This
is the refinement loop for the pretokenizer's policy choices (digit
grouping, CJK handling, whitespace backtracking).
"""
import json
import re
import subprocess
import sys

BLOB = "/Users/jc/.ollama/models/blobs/sha256-85e4a5b7b8ef0e48af0e8658f5aaab9c2324c76c1641493f4d1e25fce54b18b9"

TESTS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "don't can't we're I'll you've he's it'd she'S",
    "1234567890",
    "3.14159265358979",
    "2024-12-03",
    "1,000,000",
    "0x1F 0b1010",
    "café naïve résumé",
    "Ελληνικά",
    "中文测试",
    "日本語のテスト",
    "한국어 테스트",
    "mixed中English文",
    "a  b",
    "a   b",
    "trailing spaces   ",
    "  leading",
    "line1\nline2\n\nline3",
    "a\r\nb",
    "tabs\tand\tmore\ttabs",
    "def f(x): return x**2  # comment",
    "{}[]()<>=+-*/%^&|~`';:@#$?\\|_.>,<",
    "$100 @user #tag https://example.com/path?q=1",
    "🚀🎉 emoji mix🎉",
    "e\u0301 combining accent",
    "<|im_start|>user\nhello",
    "hello <|im_end|>",
    "   ",
    "\n\n\n",
    "x" * 200,
]


def main():
    gguf = sys.argv[1] if len(sys.argv) > 1 else BLOB

    fails = 0
    for text in TESTS:
        ours = json.loads(
            subprocess.run(
                ["./build/amg", "tokenize", "--json", gguf, text],
                capture_output=True, text=True, check=True).stdout)["ids"]

        proc = subprocess.run(
            ["llama-tokenize", "-m", gguf, "-p", text],
            capture_output=True, text=True, errors="replace", check=True)
        theirs = [int(m) for m in re.findall(r"^\s*(\d+) ->", proc.stdout, re.M)]

        if ours == theirs:
            print(f"PASS  [{text[:40]!r}] {len(ours)} tokens")
        else:
            fails += 1
            k = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b),
                     min(len(ours), len(theirs)))
            print(f"FAIL  [{text[:40]!r}] ours={len(ours)} theirs={len(theirs)} "
                  f"first diff at {k}: ours {ours[max(0,k-2):k+3]} "
                  f"theirs {theirs[max(0,k-2):k+3]}")
    print(f"\n{len(TESTS) - fails}/{len(TESTS)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
