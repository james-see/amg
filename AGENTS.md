# amg — agent guide

Metal-native LLM inference runtime for Apple Silicon (M3–M5): C++ core,
thin C API, hand-written Metal kernels, one unified-memory arena.

- Snapshot of what exists today: [`summary.md`](summary.md)
- Working queue + next steps: [`TODO.md`](TODO.md)
- Full plan, baselines, experiment log: [`project-plan.md`](project-plan.md) (§14 is the process log)

## Gate order (every change, cheapest first — stop at the first failure)

Model file paths used throughout (exact):
- 4B anchor: `~/.ollama/models/blobs/sha256-85e4a5b7b8ef0e48af0e8658f5aaab9c2324c76c1641493f4d1e25fce54b18b9`
- 30B target: `bench/models/qwen3-30b-a3b-q4km/Qwen3-30B-A3B-Q4_K_M.gguf`
- 0.6B draft: `~/.ollama/models/blobs/sha256-7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa`

```sh
# 1. build
cmake --build build -j 8                      # expect: 0 errors

# 2-3. unit tests (no model args needed)
./build/test_metal                            # runtime + ICB probes
./build/test_kernels                          # kernels vs CPU mirror

# 4. per-layer GPU-vs-CPU-mirror gate (both models)
./build/amg fwdcmp ~/.ollama/models/blobs/sha256-85e4a5b7b8ef0e48af0e8658f5aaab9c2324c76c1641493f4d1e25fce54b18b9
./build/amg fwdcmp bench/models/qwen3-30b-a3b-q4km/Qwen3-30B-A3B-Q4_K_M.gguf
#    ICB vs classic A/B: prefix AMG_ICB_QUEUE=1 (ICB is opt-in --
#    classic is the default since the 2026-12-08 A/B).

# 5. batched verify gate
./build/amg fwdcmp-batch <same model paths as above>

# 6. goldens + tokenizer (vs llama.cpp reference)
python3 bench/golden_diff.py                  # 4B 5/5; 30B 4/5 + 1 tie
python3 bench/tokenize_diff.py                # 31/31
```

Other useful CLI invocations:

```sh
./build/amg probe                             # device + capabilities
./build/amg bench --selftest                  # ~3.7 ms = healthy canary
./build/amg bench --decode <model.gguf> --tokens 128   # timed decode loop
./build/amg chat <model.gguf> --prompt "Say hello." --max-tokens 8
./build/amg specc <target.gguf> <draft.gguf> --prompt "..." --k 3 --check
./build/amg info <model.gguf>                 # metadata + arena plan
./build/amg tokenize <model.gguf> --json "hello world"
```

Notes:
- `fwdcmp` takes the model as the 2nd positional arg; options are
  `--prompt "..."` and `--gen N` (N = CPU greedy generation tokens).
- `chat` options: `--prompt`, `--max-tokens` (default 128), `--max-ctx`
  (default 2048), `--quiet`.
- `specc` options: `--prompt`, `--k` (draft length), `--max-tokens`,
  `--max-ctx`, `--check` (prove token-exact vs plain greedy), `--quiet`.
- `bench --decode` options: `--tokens N`, `--max-ctx N`.

## Timeout discipline (learned the hard way)

- Each test binary normally finishes in <1 s; give every run a ≤60 s
  timeout and kill on expiry.
- A 0%-CPU no-output process is a stalled command buffer, not "slow" —
  read the flushed log once, then kill.
- Never leave two GPU processes alive (two 30B processes deadlocked the
  GPU; SIGKILL wedged it until reboot).

## Stall triage

- `test_kernels` prints `[step N]` / `[run] name grid=…` lines with
  flush; the last line before the stall names the failing dispatch.
- `AMG_DUMP_QUEUE=1` dumps the built queue (caught two stale-edit bugs
  where old kernel names dispatched against the new arena layout).

## Env hooks

| Variable | Effect |
|---|---|
| `AMG_ICB_QUEUE=1` | ICB pre-encoded path (opt-in; classic is the default since the 2026-12-08 A/B: 1.7x regression on 30B) |
| `AMG_CLASSIC_QUEUE=1` | legacy force-classic (now a no-op — classic is already the default; kept so old scripts keep working) |
| `AMG_DEBUG_DUMP=1` | per-layer dbg dumps incl. `f norm` / `f logits` |
| `AMG_DEBUG_TIME` | per-phase GPU timing |
| `AMG_DUMP_QUEUE` | dump the built dispatch queue |
| `AMG_DUMP_TOPK` | top-k logits per step |
| `AMG_BATCH_LAYERS` / `AMG_BATCH_PART` | layer/part bisection |
| `AMG_DISPATCH_FROM` / `AMG_DISPATCH_TO` | encode only dispatches [FROM,TO) in `kernel_run_batch` (queue bisection) |
| `AMG_GEMM_AS_GEMV` | force gemm→gemv swap for A/B |
| `AMG_BENCH_GEMM` / `AMG_BENCH_MOE` | 48-deep micro-bench canaries |
| `AMG_ICB_TWO=1` | 2-command ordering probe in test_metal |
| `AMG_CLASSIC_PIPELINE=1` | force classic pipeline creation (A/B vs the MTL4-compiler path) |

## Known gotchas

- Multi-edit python scripts assert-before-write: a mid-script failure
  silently discards earlier edits — do edits one at a time with the edit
  tool, or verify with `AMG_DUMP_QUEUE`.
- NaN silently passes rel-err comparisons (`NaN > worst` is false) —
  mask NaN/Inf from synthetic d-scalars, bound d < 2 in tests.
- First GPU touch of a fresh arena costs ~12 ms of page faults — warm up
  before timing anything.
- Post-reboot: check `uptime` load (<5) and GPU-time % (>90) before
  trusting any number; selftest canary ~3.7 ms = healthy machine.
- Classic ICBs freeze `constant` args at encode; device-pointer bindings
  stay live (full recipe in TODO item 8).
- Signature changes to kernels must land in BOTH directions in the same
  tree state: kernel params AND every queue-push args/buffers AND the
  unit-test bindings. A half-updated tree fails tests with errors that
  look like new GPU bugs but are binding-order mismatches — check the
  test's `run(...)` buffer list against the kernel's `[[buffer(N)]]`
  list before diagnosing anything else.
- When a full-model run misbehaves but standalone tests pass, bisect the
  queue before hypothesizing: `AMG_DISPATCH_FROM`/`AMG_DISPATCH_TO`
  restricts `kernel_run_batch` to a dispatch range; the P-dump block
  (`AMG_DEBUG_DUMP=1` + `AMG_BATCH_LAYERS=1` on `fwdcmp`) shows the
  first layer whose outputs are zero. One dispatch that reads correct
  args and writes zeros is a process-context problem, not a queue
  bug — enumerate what differs between the failing process and the
  passing probe (init order, arena size, pipeline count) and flip one
  at a time; don't re-diff source trees that are already byte-equal.
- An A/B env-hook only proves something when the run it alters actually
  changes the output; a hook that changes nothing must be re-verified
  (wrong build dir, dead code path, or the flag read before the value
  it gates was set -- check `FLUSH0`/`SNAPFLUSH` log lines to confirm
  the hook is even on the executed path).
- Reserved buffer ids are allocator territory: `next_buffer_id` starts
  at 2 because id 1 is `kArenaBufferId` (arena). The 2026-12-08
  zero-write arc was `buffer_create(16)` for pos_block handing out
  id 1 and CLOBBERING the arena binding — every `aid` bind then hit a
  16-byte buffer (h=0 or NaN, run-dependent). Any new runtime id space
  (buffers, ICBs, pipelines) must never overlap a reserved constant;
  assert the collision in the allocator.
- `MTLIndirectComputeCommand` only offers `concurrentDispatch*`: adjacent
  ICB commands may overlap unless you call `[cmd setBarrier]` on the
  next command. Layer kernels that read the previous kernel's output
  (kv_write -> flash) silently race without it: nondeterministic
  garbage in exactly one stage while everything upstream stays
  byte-identical. The classic single-encoder path serializes for free;
  any new ICB-based path needs the barriers.
- A "flapping" gate (passes once, fails 10×) is not noise to rerun
  against — it is the signature of a data race or a driver-side reuse
  bug. Freeze the symptom first (N consecutive runs, note which stage
  varies vs which is byte-stable) before touching code; the varying
  stage names the racing consumer.

## Commit hygiene

- Push via ssh-over-443: `ssh://git@ssh.github.com:443/james-see/amg.git`.
- CI (macos-latest runner) environment differs from local in three
  ways that broke the build/tests until 2026-12-08 (`ac7508e` green):
  1. Older Xcode: unqualified pointer-to-local casts in .metal are
     hard errors - ALWAYS write `reinterpret_cast<const thread T *>(&local)`.
  2. Device is "Apple Paravirtual (pre-Apple9)": no MTLResidencySet
     (icb_encode can't work) and max_buffer_length ~a few GiB.
     Gate residency/ICB/giant-buffer probes on `MetalInfo
     .residency_sets_supported` / `max_buffer_length`; skip with a
     printed SKIPPED line, never fail.
  3. A new gate must consider CI *before* push: CI has run these tests
     only since the Dec 5 build fix; every capability assumption baked
     into a test will meet the Paravirtual device first there.
- CI green on GitHub Actions; keep the gate scripts (`golden_diff.py`,
  `tokenize_diff.py`) runnable there minus the model blobs (local-only).
