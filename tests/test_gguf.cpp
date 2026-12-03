/* GGUF parser + model-plan round-trip tests. Builds a synthetic GGUF with
 * amg::GgufWriter, parses it back with amg::gguf_parse, and checks metadata,
 * tensor layout, hyperparams, arena planning, and error paths.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "amg/amg.h"
#include "gguf.hpp"
#include "gguf_writer.hpp"
#include "model_plan.hpp"

static int g_failures = 0;

#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                     \
    }                                                                   \
  } while (0)

static std::vector<uint8_t> pattern_bytes(size_t n, uint8_t seed) {
  std::vector<uint8_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = uint8_t(i * 7 + seed);
  return v;
}

static std::vector<uint8_t> make_fixture() {
  amg::GgufWriter w;
  w.kv_string("general.architecture", "qwen3moe");
  w.kv_string("general.name", "amg-fixture");
  w.kv_string("general.quantization", "Q4_K_M");
  w.kv_u32("general.file_type", 15);
  w.kv_u32("qwen3moe.block_count", 48);
  w.kv_u64("qwen3moe.context_length", 40960);
  w.kv_u32("qwen3moe.embedding_length", 2048);
  w.kv_u32("qwen3moe.feed_forward_length", 768);
  w.kv_u32("qwen3moe.vocab_size", 151936);
  w.kv_u32("qwen3moe.expert_count", 128);
  w.kv_u32("qwen3moe.expert_used_count", 8);
  w.kv_u32("qwen3moe.expert_feed_forward_length", 768);
  w.kv_u32("qwen3moe.attention.head_count", 32);
  w.kv_u32("qwen3moe.attention.head_count_kv", 4);
  w.kv_u32("qwen3moe.attention.key_length", 128);
  w.kv_u32("qwen3moe.attention.value_length", 128);
  w.kv_f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
  w.kv_u32("qwen3moe.rope.freq_base", 1000000);
  w.kv_array_string("tokenizer.ggml.tokens", {"<pad>", "hello", "world", "!"});

  w.tensor("token_embd.weight", 0, {64, 32}, pattern_bytes(64 * 32 * 4, 1));
  w.tensor("blk.0.attn_q.weight", 8, {32, 4}, pattern_bytes(4 * 34, 2));
  w.tensor("blk.0.ffn_gate_exps.weight", 12, {256, 2}, pattern_bytes(2 * 144, 3));
  w.tensor("output.weight", 14, {256}, pattern_bytes(210, 4));
  return w.finalize();
}

static void write_file(const char *path, const std::vector<uint8_t> &b) {
  FILE *f = std::fopen(path, "wb");
  if (!f) {
    std::fprintf(stderr, "cannot write %s\n", path);
    std::exit(1);
  }
  std::fwrite(b.data(), 1, b.size(), f);
  std::fclose(f);
}

int main() {
  const char *fixture_path = "amg_test_fixture.gguf";

  /* --- 1. writer -> parser round-trip --- */
  const std::vector<uint8_t> bytes = make_fixture();
  write_file(fixture_path, bytes);

  std::string err;
  amg::GgufFile f = amg::gguf_parse(fixture_path, &err);
  CHECK(err.empty());
  CHECK(f.version() == 3);
  CHECK(f.alignment() == 32);
  CHECK(f.tensor_count() == 4);
  CHECK(f.file_size() == bytes.size());

  CHECK(f.meta_string("general.architecture") == "qwen3moe");
  CHECK(f.meta_string("general.name") == "amg-fixture");
  CHECK(f.meta_string("general.quantization") == "Q4_K_M");
  CHECK(f.meta_u64("qwen3moe.block_count") == 48);
  CHECK(f.meta_u64("qwen3moe.context_length") == 40960);
  CHECK(f.meta_number("qwen3moe.attention.layer_norm_rms_epsilon") != 0.0);

  const amg::GgufValue *toks = f.find_meta("tokenizer.ggml.tokens");
  CHECK(toks != nullptr);
  CHECK(toks->kind == amg::GgufValue::ARRAY);
  CHECK(toks->arr.size() == 4);
  CHECK(toks->arr[1].s == "hello");

  const auto &ts = f.tensors();
  CHECK(ts.size() == 4);

  CHECK(ts[0].name == "token_embd.weight");
  CHECK(ts[0].type == 0); /* F32 */
  CHECK(ts[0].n_elements == 64 * 32);
  CHECK(ts[0].data_size == 64 * 32 * 4);

  CHECK(ts[1].name == "blk.0.attn_q.weight");
  CHECK(ts[1].type == 8); /* Q8_0 */
  CHECK(ts[1].n_elements == 128);
  CHECK(ts[1].data_size == 4 * 34);

  CHECK(ts[2].name == "blk.0.ffn_gate_exps.weight");
  CHECK(ts[2].type == 12); /* Q4_K */
  CHECK(ts[2].n_elements == 512);
  CHECK(ts[2].data_size == 2 * 144);

  CHECK(ts[3].name == "output.weight");
  CHECK(ts[3].type == 14); /* Q6_K */
  CHECK(ts[3].n_elements == 256);
  CHECK(ts[3].data_size == 210);

  for (const auto &t : ts) {
    CHECK(t.rel_offset % f.alignment() == 0);
    const uint8_t *d = f.tensor_data(t);
    CHECK(d != nullptr);
    CHECK(d[0] == 0 * 7 + uint8_t(1 + size_t(&t - &ts[0]))); /* per-tensor seed 1..4 */
  }

  /* --- 2. hyperparam extraction --- */
  const amg::ModelHyperparams hp = amg::extract_hyperparams(f);
  CHECK(hp.valid);
  CHECK(hp.architecture == "qwen3moe");
  CHECK(hp.block_count == 48);
  CHECK(hp.embedding_length == 2048);
  CHECK(hp.head_count == 32);
  CHECK(hp.head_count_kv == 4);
  CHECK(hp.head_dim() == 128);
  CHECK(hp.vocab_size == 151936);
  CHECK(hp.context_length == 40960);
  CHECK(hp.expert_count == 128);
  CHECK(hp.expert_used_count == 8);
  CHECK(hp.expert_feed_forward_length == 768);
  CHECK(hp.rope_freq_base == 1000000);

  /* --- 3. arena plan --- */
  uint64_t raw = 0;
  for (const auto &t : ts) raw += t.data_size;
  const amg::ModelPlan plan = amg::plan_arena(hp, raw, 1024);
  CHECK(plan.regions.size() == 4);
  CHECK(plan.regions[0].name == "weights");
  CHECK(plan.regions[1].name == "kv_cache");
  CHECK(plan.regions[2].name == "activations");
  CHECK(plan.regions[3].name == "constants");
  /* kv = 2 (K+V) * 48 layers * 4 kv_heads * 128 dim * 4 bytes (fp32 v0) * 1024 */
  CHECK(plan.kv_bytes == 2ull * 48 * 4 * 128 * 4 * 1024);
  for (const auto &r : plan.regions) {
    CHECK(r.offset % (64 * 1024) == 0);
    CHECK(r.bytes % (64 * 1024) == 0);
  }
  uint64_t sum = 0;
  for (const auto &r : plan.regions) sum += r.bytes;
  CHECK(plan.total == sum);
  CHECK(plan.regions[0].bytes >= raw); /* weights region covers raw bytes */

  /* --- 4. corrupt magic rejected --- */
  std::vector<uint8_t> bad = bytes;
  bad[0] = 'X';
  const char *bad_path = "amg_test_bad.gguf";
  write_file(bad_path, bad);
  amg::GgufFile fb = amg::gguf_parse(bad_path, &err);
  CHECK(!err.empty());
  CHECK(fb.version() == 0);
  std::remove(bad_path);

  /* --- 5. tensor-type policy --- */
  CHECK(amg::tensor_type_supported(0));   /* F32 */
  CHECK(amg::tensor_type_supported(1));   /* F16 */
  CHECK(amg::tensor_type_supported(25));  /* BF16 */
  CHECK(amg::tensor_type_supported(8));  /* Q8_0 */
  CHECK(amg::tensor_type_supported(12)); /* Q4_K */
  CHECK(amg::tensor_type_supported(14)); /* Q6_K */
  CHECK(!amg::tensor_type_supported(2));  /* Q4_0: not in v1 policy */
  CHECK(!amg::tensor_type_supported(20)); /* IQ4_NL: not in v1 policy */

  /* --- 6. C API: plan-only info path --- */
  amg_model_info info;
  CHECK(amg_model_info_from_path(fixture_path, 1024, &info) == AMG_OK);
  CHECK(info.gguf_version == 3);
  CHECK(info.n_layers == 48);
  CHECK(info.head_dim == 128);
  CHECK(info.expert_count == 128);
  CHECK(info.n_regions == 4);
  CHECK(info.arena_bytes == plan.total);
  CHECK(info.arena_allocated == 0);
  CHECK(std::strcmp(info.architecture, "qwen3moe") == 0);

  std::remove(fixture_path);

  if (g_failures) {
    std::fprintf(stderr, "test_gguf: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("test_gguf: all checks passed\n");
  return 0;
}
