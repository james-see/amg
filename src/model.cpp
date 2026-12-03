#include "model.hpp"

#include <algorithm>
#include <cstring>
#include <map>

namespace amg {

namespace {

constexpr uint64_t kTensorAlign = 32;   /* matches GGUF's data alignment */
constexpr uint64_t kRegionAlign = 64 * 1024;

uint64_t align_up(uint64_t x, uint64_t a) { return ((x + a - 1) / a) * a; }

/* Required per-layer tensors for qwen3 dense (llama.cpp naming). The
 * o-projection name varies across GGUF writers: try `name`, then `alt`. */
struct LayerTensor {
  const char *name;
  const char *alt;
};
const LayerTensor kLayerTensors[] = {
    {"attn_norm.weight", nullptr},
    {"attn_q.weight", nullptr},
    {"attn_k.weight", nullptr},
    {"attn_v.weight", nullptr},
    {"attn_output.weight", "attn_o.weight"},
    {"attn_q_norm.weight", nullptr},
    {"attn_k_norm.weight", nullptr},
    {"ffn_norm.weight", nullptr},
    {"ffn_gate.weight", nullptr},
    {"ffn_up.weight", nullptr},
    {"ffn_down.weight", nullptr},
};

}  // namespace

bool ModelGraph::build(const GgufFile &f, const ModelHyperparams &hp, std::string *err) {
  const auto fail = [&](const std::string &msg) {
    if (err) *err = msg;
    return false;
  };

  if (hp.architecture != "qwen3") {
    return fail("model graph for architecture '" + hp.architecture +
                "' arrives later in the plan (qwen3 dense is the P1 scope; "
                "qwen3moe in P3; qwen3.6/inkling in P5+)");
  }
  if (!hp.valid) {
    return fail("incomplete hyperparameters -- cannot build a graph");
  }

  /* Name -> GGUF tensor info index. */
  std::map<std::string, const GgufTensorInfo *> by_name;
  for (const auto &t : f.tensors()) by_name[t.name] = &t;

  tensors_.clear();
  uint64_t cursor = 0;

  auto add = [&](const GgufTensorInfo &info, const char *name,
                 bool tied) -> bool {
    TensorRef r;
    r.name = name;
    r.ggml_type = info.type;
    r.dims = info.dims;
    r.nbytes = info.data_size;
    r.src = f.tensor_data(info);
    if (!r.nbytes || !r.src) {
      fail(std::string("tensor '") + name + "' has unknown size or unreadable data");
      return false;
    }
    if (!tied) {
      r.arena_offset = align_up(cursor, kTensorAlign);
      cursor = r.arena_offset + r.nbytes;
    }
    r.tied = tied;
    tensors_.push_back(std::move(r));
    return true;
  };

  /* Globals. */
  auto it = by_name.find("token_embd.weight");
  if (it == by_name.end()) return fail("missing tensor token_embd.weight");
  if (!add(*it->second, "token_embd.weight", false)) return false;

  it = by_name.find("output_norm.weight");
  if (it == by_name.end()) return fail("missing tensor output_norm.weight");
  if (!add(*it->second, "output_norm.weight", false)) return false;

  /* output.weight may be absent when embeddings are tied (Qwen3-4B):
   * alias it to token_embd. */
  it = by_name.find("output.weight");
  if (it != by_name.end()) {
    if (!add(*it->second, "output.weight", false)) return false;
  } else {
    const TensorRef &embd = tensors_.front();
    TensorRef r;
    r.name = "output.weight";
    r.ggml_type = embd.ggml_type;
    r.dims = embd.dims;
    r.nbytes = embd.nbytes;
    r.arena_offset = embd.arena_offset; /* aliased */
    r.src = embd.src;
    r.tied = true;
    tensors_.push_back(std::move(r));
  }

  /* Layers. */
  n_layers_ = hp.block_count;
  for (uint32_t l = 0; l < n_layers_; ++l) {
    for (const auto &lt : kLayerTensors) {
      std::string name = "blk." + std::to_string(l) + "." + lt.name;
      auto li = by_name.find(name);
      if (li == by_name.end() && lt.alt) {
        /* Alternate naming used by some GGUF writers. */
        std::string alt_name = "blk." + std::to_string(l) + "." + lt.alt;
        li = by_name.find(alt_name);
        if (li != by_name.end()) name = alt_name;
      }
      if (li == by_name.end()) return fail("missing tensor " + name);
      if (!add(*li->second, name.c_str(), false)) return false;
    }
  }

  weights_bytes_ = align_up(cursor, kRegionAlign);
  return true;
}

const TensorRef *ModelGraph::find(const std::string &name) const {
  for (const auto &t : tensors_) {
    if (t.name == name) return &t;
  }
  return nullptr;
}

uint64_t ModelGraph::repack(uint8_t *dst_base, std::string *err) const {
  uint64_t copied = 0;
  for (const auto &t : tensors_) {
    if (t.tied) continue; /* aliased to another tensor */
    uint8_t *dst = dst_base + t.arena_offset;
    std::memcpy(dst, t.src, size_t(t.nbytes));
    copied += t.nbytes;
  }
  if (err) err->clear();
  return copied;
}

bool ModelGraph::verify(const uint8_t *dst_base, std::string *err) const {
  if (tensors_.empty()) {
    if (err) *err = "graph is empty";
    return false;
  }
  auto check = [&](const TensorRef &t) -> bool {
    if (t.tied) return true;
    if (t.nbytes < 64) return true; /* spot checks need at least a line */
    const uint8_t *dst = dst_base + t.arena_offset;
    if (std::memcmp(dst, t.src, 64) != 0) return false;
    if (std::memcmp(dst + t.nbytes - 64, t.src + t.nbytes - 64, 64) != 0) {
      return false;
    }
    return true;
  };
  /* First, middle, last tensors. */
  const size_t idxs[] = {0, tensors_.size() / 2, tensors_.size() - 1};
  for (size_t i : idxs) {
    if (!check(tensors_[i])) {
      if (err) *err = "repack verification failed for '" + tensors_[i].name + "'";
      return false;
    }
  }
  return true;
}

}  // namespace amg
