# bench/

Baseline capture lives here (P0, in progress).

Planned contents:

- `baselines/` — pinned-build tok/s captures of llama.cpp (Metal), MLX, and
  Ollama (`inkling-2-mini:26b-a5b-nvfp4`, MLX backend) run on the project's
  primary machine (M4 Max, 128GB), batch-1, before any amg kernel is written.
- `prompts/` — fixed prompt set + generation lengths used by every capture.
- `results/` — JSON outputs, one artifact per (runtime, model, quant, run),
  plus the comparison-table generator.

Every performance claim in this repo cites one of these artifacts.
