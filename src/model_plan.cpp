#include "model_plan.hpp"

#include <algorithm>

namespace amg {

bool tensor_type_supported(uint32_t t) {
  switch (t) {
    case 0:   /* F32  */
    case 1:   /* F16  */
    case 25:  /* BF16 */
    case 8:   /* Q8_0 */
    case 12:  /* Q4_K (Q4_K_M bodies) */
    case 14:  /* Q6_K (Q4_K_M heads/embeddings) */
      return true;
    default:
      return false;
  }
}

ModelHyperparams extract_hyperparams(const GgufFile &f) {
  ModelHyperparams hp;
  hp.architecture = f.meta_string("general.architecture");
  hp.name = f.meta_string("general.name");
  hp.quantization = f.meta_string("general.quantization");
  if (hp.architecture.empty()) return hp; /* valid stays false */

  const std::string p = hp.architecture + ".";
  hp.block_count = f.meta_u64(p + "block_count");
  hp.embedding_length = f.meta_u64(p + "embedding_length");
  hp.feed_forward_length = f.meta_u64(p + "feed_forward_length");
  hp.vocab_size = f.meta_u64(p + "vocab_size");
  if (!hp.vocab_size) {
    /* llama.cpp files usually omit <arch>.vocab_size and derive it from
     * the tokenizer vocabulary instead. */
    if (const GgufValue *toks = f.find_meta("tokenizer.ggml.tokens")) {
      if (toks->kind == GgufValue::ARRAY) hp.vocab_size = uint32_t(toks->arr.size());
    }
  }
  hp.context_length = f.meta_u64(p + "context_length");
  hp.head_count = f.meta_u64(p + "attention.head_count");
  hp.head_count_kv = f.meta_u64(p + "attention.head_count_kv");
  hp.key_length = f.meta_u64(p + "attention.key_length");
  hp.value_length = f.meta_u64(p + "attention.value_length");
  hp.expert_count = f.meta_u64(p + "expert_count");
  hp.expert_used_count = f.meta_u64(p + "expert_used_count");
  hp.expert_feed_forward_length = f.meta_u64(p + "expert_feed_forward_length");
  hp.rms_eps = f.meta_number(p + "attention.layer_norm_rms_epsilon");
  hp.rope_freq_base = f.meta_number(p + "rope.freq_base");

  hp.valid = hp.block_count && hp.embedding_length && hp.head_count && hp.vocab_size;
  return hp;
}

ModelPlan plan_arena(const ModelHyperparams &hp, uint64_t raw_tensor_bytes,
                     uint32_t max_context) {
  constexpr uint64_t kAlign = 64 * 1024;
  auto align = [](uint64_t x) { return ((x + kAlign - 1) / kAlign) * kAlign; };

  ModelPlan plan;

  uint64_t weights = align(std::max<uint64_t>(raw_tensor_bytes, 1));

  uint64_t kv_exact = 0;
  if (hp.valid) {
    /* K + V per token per layer. v0 stores the cache in fp32; P2 moves it
     * to fp16 (halving this) and later Q8-KV. */
    kv_exact = 2ull * hp.block_count * hp.head_count_kv * hp.head_dim() * 4ull * max_context;
  }
  uint64_t kv = align(std::max<uint64_t>(kv_exact, 1));

  uint64_t activations = 64ull << 20; /* P0 placeholder */
  uint64_t constants = 16ull << 20;    /* P0 placeholder */

  struct Spec {
    const char *name;
    uint64_t bytes;
  };
  const Spec specs[] = {
      {"weights", weights},
      {"kv_cache", kv},
      {"activations", align(activations)},
      {"constants", align(constants)},
  };

  uint64_t off = 0;
  for (const auto &s : specs) {
    ArenaRegion r;
    r.name = s.name;
    r.offset = off;
    r.bytes = s.bytes;
    off += s.bytes;
    plan.regions.push_back(std::move(r));
  }
  plan.kv_bytes = kv_exact;
  plan.total = off;
  return plan;
}

}  // namespace amg
