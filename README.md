# amg

A Metal-native LLM inference runtime for Apple Silicon (M3–M5). Thin C API, fused kernels, pre-encoded command buffers, one unified memory arena — built to match or beat the fastest Apple-Silicon runtimes (BaseRT, lithos-metal, llama.cpp Metal, MLX) at batch-1 tokens/sec.

**Status: P0 (foundation).** Build system, from-scratch GGUF parsing, Metal device/arena runtime, kernel round-trip self-test, CLI. No model inference yet. See [`project-plan.md`](project-plan.md) for the full phased roadmap (P0–P7).

## Why amg

- **Decode on big MoE models is bandwidth-bound** — every serious runtime converges within ~10% there. The winnable games are prefill, small-model decode, and effective tok/s via speculative decoding. amg is designed around those three.
- **Per-operator dispatch overhead is the tax amg exists to kill.** Hand-fused layer kernels + pre-encoded indirect command buffers + a zero-allocation decode loop (one submit, one sync per step).
- **Looped models amplify the win.** Models like Inkling-2-Mini run 48 layer-applications per token — per-op runtimes pay ~2× dispatches for 1.6× the work. Fusion is worth double there.

## Build

Requires macOS 26+, CMake ≥ 3.28, and Xcode command line tools (Metal toolchain).

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Use (P0)

```sh
build/amg probe                  # device + Metal capability report
build/amg demo-fixture f.gguf    # write a synthetic qwen3moe-shaped GGUF
build/amg info f.gguf            # full GGUF dump + unified-arena plan
build/amg bench --selftest       # Metal round-trip: arena + kernels + verify
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Thin C API — amg_init / amg_execute / amg_synchronize / amg_free
├─────────────────────────────────────────────────────────────┤
│  Pre-encoded command buffers (pool per shape, replayed per step)
│  GPU-resident control state; one submit + one sync per step
├─────────────────────────────────────────────────────────────┤
│  Fused kernels (layer-wise):
│  GEMM(+dequant) │ Attention(+RoPE/mask) │ MoE routing(+top-k)
├─────────────────────────────────────────────────────────────┤
│  Unified memory arena: Weights │ KV cache │ Activations │ Constants
├─────────────────────────────────────────────────────────────┤
│  Apple Silicon GPU — M3 / M4 / M5
└─────────────────────────────────────────────────────────────┘
  Speculative decode: DRAFT → VERIFY & ACCEPT
```

- **Public API** (`include/amg/amg.h`): a step engine. Token ids in, logits out. Tokenization/sampling are the application's job.
- **Weights**: GGUF in (Q4_K_M, Q8_0) → repacked at load into amg's unified in-memory layout. NVFP4/MXFP8 safetensors arrive with P5 (Inkling-2-Mini).
- **Kernels**: Metal Shading Language, compiled to a `.metallib` at build time and embedded in the library — no runtime shader compilation.

## Roadmap

| Phase | Deliverable |
|---|---|
| **P0** (now) | Build, GGUF parser, Metal runtime, arena, CLI, baselines |
| P1 | Qwen3-4B dense end-to-end (prefill + decode), `amg chat` |
| P2 | Tiled dequant GEMM, fused attention, chunked prefill, pre-encoded buffers |
| P3 | MoE: fused routing + grouped expert GEMM (Qwen3-30B-A3B) |
| P4 | Layer-wise fusion + ICB replay + speculative decoding |
| P5 | Inkling-2-Mini: NVFP4, looped layers, MTP-head spec decode |
| P6 | (stretch) Qwen3.6-35B-A3B hybrid GDN |
| P7 | Full benchmark suite, docs, API freeze, v1 |

## Prior art & credit

amg's design stands on published work we verified rather than re-derived: lithos-metal (Apache-2.0) for layer-wise fusion and indirect-command-buffer findings, BaseRT for overhead-elimination economics, llama.cpp and MLX as the baselines to beat. See the plan for sources.

## License

Apache-2.0 — see [LICENSE](LICENSE).
