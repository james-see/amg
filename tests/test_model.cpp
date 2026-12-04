/* P1.1 model-graph tests: build a synthetic qwen3-dense GGUF, parse it,
 * build the graph, repack into a heap buffer, and verify. Also covers the
 * vocab-size fallback and the tied-embedding alias.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "gguf_writer.hpp"
#include "dequant.hpp"
#include "model.hpp"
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

/* Block sizes under test: Q4_K 144B/256e, Q8_0 34B/32e, F32 4B/1e. */
static size_t q4k_bytes(uint64_t elems) { return (elems / 256) * 144; }
static size_t q8_0_bytes(uint64_t elems) { return (elems / 32) * 34; }

/* layer 0 uses the alternate o-projection name (attn_o.weight); layer 1
 * uses the primary one (attn_output.weight) -- both paths must build. */
static void add_layer(amg::GgufWriter &w, int l, uint8_t seed,
                      const char *o_name) {
  const std::string p = "blk." + std::to_string(l) + ".";
  w.tensor(p + "attn_norm.weight", 0, {64}, pattern_bytes(64 * 4, seed));
  w.tensor(p + "attn_q.weight", 8, {64, 64}, pattern_bytes(q8_0_bytes(64 * 64), seed + 1));
  w.tensor(p + "attn_k.weight", 8, {64, 32}, pattern_bytes(q8_0_bytes(64 * 32), seed + 2));
  w.tensor(p + "attn_v.weight", 8, {64, 32}, pattern_bytes(q8_0_bytes(64 * 32), seed + 3));
  w.tensor(p + o_name, 8, {64, 64}, pattern_bytes(q8_0_bytes(64 * 64), seed + 4));
  w.tensor(p + "attn_q_norm.weight", 0, {16}, pattern_bytes(16 * 4, seed + 5));
  w.tensor(p + "attn_k_norm.weight", 0, {16}, pattern_bytes(16 * 4, seed + 6));
  w.tensor(p + "ffn_norm.weight", 0, {64}, pattern_bytes(64 * 4, seed + 7));
  w.tensor(p + "ffn_gate.weight", 12, {64, 512}, pattern_bytes(q4k_bytes(64 * 512), seed + 8));
  w.tensor(p + "ffn_up.weight", 12, {64, 512}, pattern_bytes(q4k_bytes(64 * 512), seed + 9));
  w.tensor(p + "ffn_down.weight", 12, {512, 64}, pattern_bytes(q4k_bytes(512 * 64), seed + 10));
}

static std::vector<uint8_t> make_qwen3_fixture(bool skip_ffn_up_layer1) {
  amg::GgufWriter w;
  w.kv_string("general.architecture", "qwen3");
  w.kv_string("general.name", "amg-model-test");
  w.kv_string("general.quantization", "Q4_K_M");
  w.kv_u32("qwen3.block_count", 2);
  w.kv_u32("qwen3.embedding_length", 64);
  w.kv_u32("qwen3.feed_forward_length", 512);
  w.kv_u32("qwen3.attention.head_count", 4);
  w.kv_u32("qwen3.attention.head_count_kv", 2);
  w.kv_u32("qwen3.attention.key_length", 16);
  w.kv_u32("qwen3.attention.value_length", 16);
  w.kv_u64("qwen3.context_length", 1024);
  w.kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
  w.kv_u32("qwen3.rope.freq_base", 1000000);
  /* No qwen3.vocab_size key on purpose: exercises the tokenizer fallback. */
  std::vector<std::string> tokens;
  for (int i = 0; i < 128; ++i) tokens.push_back("t" + std::to_string(i));
  w.kv_array_string("tokenizer.ggml.tokens", tokens);

  w.tensor("token_embd.weight", 12, {64, 128},
           pattern_bytes(q4k_bytes(64 * 128), 100));
  w.tensor("output_norm.weight", 0, {64}, pattern_bytes(64 * 4, 101));
  /* No output.weight: embeddings are tied (Qwen3-4B style). */
  add_layer(w, 0, 10, "attn_o.weight");      /* alternate o-projection name */
  add_layer(w, 1, 50, "attn_output.weight"); /* primary name */
  if (skip_ffn_up_layer1) {
    /* The writer has no delete; rebuild instead below.
     * (Handled by the caller with a different fixture.) */
  }
  return w.finalize();
}

static std::vector<uint8_t> make_broken_fixture() {
  amg::GgufWriter w;
  w.kv_string("general.architecture", "qwen3");
  w.kv_u32("qwen3.block_count", 2);
  w.kv_u32("qwen3.embedding_length", 64);
  w.kv_u32("qwen3.attention.head_count", 4);
  w.kv_u32("qwen3.attention.head_count_kv", 2);
  w.kv_u32("qwen3.attention.key_length", 16);
  w.kv_u32("qwen3.attention.value_length", 16);
  w.kv_u32("qwen3.feed_forward_length", 512);
  std::vector<std::string> tokens;
  for (int i = 0; i < 128; ++i) tokens.push_back("t" + std::to_string(i));
  w.kv_array_string("tokenizer.ggml.tokens", tokens);

  w.tensor("token_embd.weight", 0, {64, 128}, pattern_bytes(64 * 128 * 4, 100));
  w.tensor("output_norm.weight", 0, {64}, pattern_bytes(64 * 4, 101));
  add_layer(w, 0, 10, "attn_output.weight");
  /* blk.1 is missing entirely -> build must fail naming blk.1 tensors. */
  return w.finalize();
}

static void write_file(const char *path, const std::vector<uint8_t> &b) {
  FILE *f = std::fopen(path, "wb");
  if (!f) std::exit(1);
  std::fwrite(b.data(), 1, b.size(), f);
  std::fclose(f);
}

int main() {
  const char *good_path = "amg_test_model.gguf";
  const char *broken_path = "amg_test_model_broken.gguf";
  write_file(good_path, make_qwen3_fixture(false));
  write_file(broken_path, make_broken_fixture());

  std::string err;
  amg::GgufFile f = amg::gguf_parse(good_path, &err);
  CHECK(err.empty());
  CHECK(f.version() == 3);

  /* Vocab fallback: derived from tokenizer.ggml.tokens (no qwen3.vocab_size). */
  amg::ModelHyperparams hp = amg::extract_hyperparams(f);
  CHECK(hp.valid);
  CHECK(hp.architecture == "qwen3");
  CHECK(hp.vocab_size == 128);
  CHECK(hp.block_count == 2);
  CHECK(hp.head_dim() == 16);

  /* Graph build. */
  amg::ModelGraph g;
  CHECK(g.build(f, hp, &err));
  CHECK(err.empty());
  CHECK(g.n_layers() == 2);
  /* 2 globals + 1 tied output + 2 layers x 11 tensors. */
  CHECK(g.n_tensors() == 2 + 1 + 2 * 11);
  CHECK(g.weights_bytes() % (64 * 1024) == 0);
  CHECK(g.weights_bytes() > 0);

  /* Every non-tied tensor 32-byte aligned; offsets strictly increasing. */
  uint64_t prev_end = 0;
  for (const auto &t : g.tensors()) {
    if (t.tied) continue;
    CHECK(t.arena_offset % 32 == 0);
    CHECK(t.arena_offset >= prev_end);
    prev_end = t.arena_offset + t.nbytes;
  }

  /* Tied output aliases token_embd. */
  const amg::TensorRef *embd = g.find("token_embd.weight");
  const amg::TensorRef *out = g.find("output.weight");
  CHECK(embd != nullptr);
  CHECK(out != nullptr);
  CHECK(out->tied);
  CHECK(out->arena_offset == embd->arena_offset);
  CHECK(out->nbytes == embd->nbytes);

  /* Repack into a heap buffer (no Metal needed) and verify. */
  std::vector<uint8_t> arena(g.weights_bytes(), 0);
  const uint64_t copied = g.repack(arena.data(), &err);
  uint64_t expected = 0;
  for (const auto &t : g.tensors()) {
    if (!t.tied) expected += t.nbytes;
  }
  CHECK(copied == expected);
  CHECK(g.verify(arena.data(), &err));

  /* Spot-check content: blk.0.attn_q bytes must match the source pattern. */
  const amg::TensorRef *q0 = g.find("blk.0.attn_q.weight");
  CHECK(q0 != nullptr);
  {
    /* Repacked rows must dequant identically to raw rows (lossless). */
    const uint64_t k = q0->dims[0];
    std::vector<float> raw(k), rep(k);
    amg::dequant_row(q0->ggml_type, q0->src, k, raw.data());
    amg::dequant_row_repacked(q0->ggml_type, arena.data() + q0->arena_offset,
                              k, rep.data());
    CHECK(std::memcmp(raw.data(), rep.data(), size_t(k) * 4) == 0);
  }
  const amg::TensorRef *g0 = g.find("blk.0.ffn_gate.weight");
  CHECK(g0 != nullptr);
  {
    const uint64_t k = g0->dims[0];
    std::vector<float> raw(k), rep(k);
    amg::dequant_row(g0->ggml_type, g0->src, k, raw.data());
    amg::dequant_row_repacked(g0->ggml_type, arena.data() + g0->arena_offset,
                              k, rep.data());
    CHECK(std::memcmp(raw.data(), rep.data(), size_t(k) * 4) == 0);
  }

  /* Broken fixture: layer 1 absent -> build fails with the tensor name. */
  amg::GgufFile fb = amg::gguf_parse(broken_path, &err);
  CHECK(err.empty());
  amg::ModelHyperparams hpb = amg::extract_hyperparams(fb);
  CHECK(hpb.valid);
  amg::ModelGraph gb;
  CHECK(!gb.build(fb, hpb, &err));
  CHECK(err.find("blk.1.") != std::string::npos);

  std::remove(good_path);
  std::remove(broken_path);

  if (g_failures) {
    std::fprintf(stderr, "test_model: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("test_model: all checks passed\n");
  return 0;
}
