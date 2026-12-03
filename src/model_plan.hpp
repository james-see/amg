/* Model hyperparameter extraction from GGUF metadata + unified-arena planning.
 *
 * Hyperparams cover the Qwen3 / Qwen3MoE keys llama.cpp emits (P0 scope).
 * Unknown architectures parse fine (gguf is generic) but produce
 * valid == false and are rejected by amg_init.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf.hpp"

namespace amg {

/* Loader policy: tensor types amg can ingest in P0.
 *  - Q4_K_M files mix Q4_K and Q6_K tensors
 *  - Q8_0 files mix Q8_0 with F32/F16/BF16 (norms, small tensors)
 */
bool tensor_type_supported(uint32_t ggml_type);

struct ModelHyperparams {
  bool valid = false;
  std::string architecture; /* "qwen3", "qwen3moe", ... */
  std::string name;
  std::string quantization;

  uint64_t context_length = 0;
  uint32_t block_count = 0;
  uint32_t embedding_length = 0;
  uint32_t feed_forward_length = 0;
  uint32_t vocab_size = 0;

  uint32_t head_count = 0;
  uint32_t head_count_kv = 0;
  uint32_t key_length = 0;   /* 0 => derive from embedding/head_count */
  uint32_t value_length = 0; /* 0 => derive from embedding/head_count */

  uint32_t expert_count = 0;
  uint32_t expert_used_count = 0;
  uint32_t expert_feed_forward_length = 0;

  double rms_eps = 0.0;
  double rope_freq_base = 0.0;

  uint32_t head_dim() const {
    if (key_length) return key_length;
    if (head_count && embedding_length) return embedding_length / head_count;
    return 0;
  }
};

ModelHyperparams extract_hyperparams(const GgufFile &f);

struct ArenaRegion {
  std::string name;
  uint64_t offset = 0;
  uint64_t bytes = 0;
};

struct ModelPlan {
  std::vector<ArenaRegion> regions;
  uint64_t total = 0;
  uint64_t kv_bytes = 0; /* informative: exact KV bytes before alignment */
};

/* Compute the unified-arena plan. All regions are 64KiB aligned.
 *
 *  - weights:     upper bound = raw on-disk tensor bytes (the repacked
 *                 layout is refined in P1/P2)
 *  - kv_cache:     2 (K+V) x layers x kv_heads x head_dim x 2 bytes (fp16)
 *                 x max_context. Q8-KV halves this in P2.
 *  - activations:  P0 placeholder; sized from real layer lifetimes in P1
 *  - constants:   P0 placeholder: rope tables, masks, softcap/sampling data
 */
ModelPlan plan_arena(const ModelHyperparams &hp, uint64_t raw_tensor_bytes,
                     uint32_t max_context);

}  // namespace amg
