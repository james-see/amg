#include "model.hpp"

#include <algorithm>
#include <cstring>
#include <map>

#include "dequant.hpp"

namespace amg {

namespace {

constexpr uint64_t kTensorAlign = 32;   /* matches GGUF's data alignment */
constexpr uint64_t kRegionAlign = 64 * 1024;

uint64_t align_up(uint64_t x, uint64_t a) { return ((x + a - 1) / a) * a; }

/* Required per-layer tensors (llama.cpp naming). The o-projection name
 * varies across GGUF writers: try `name`, then `alt`. The FFN half is
 * architecture-dependent: dense qwen3 uses ffn_gate/up/down; qwen3moe
 * uses a router + 3D expert tensors ([k, rows, n_expert] slices). */
struct LayerTensor {
  const char *name;
  const char *alt;
};
const LayerTensor kAttnTensors[] = {
    {"attn_norm.weight", nullptr},
    {"attn_q.weight", nullptr},
    {"attn_k.weight", nullptr},
    {"attn_v.weight", nullptr},
    {"attn_output.weight", "attn_o.weight"},
    {"attn_q_norm.weight", nullptr},
    {"attn_k_norm.weight", nullptr},
    {"ffn_norm.weight", nullptr},
};
const LayerTensor kDenseFfnTensors[] = {
    {"ffn_gate.weight", nullptr},
    {"ffn_up.weight", nullptr},
    {"ffn_down.weight", nullptr},
};
const LayerTensor kMoeFfnTensors[] = {
    {"ffn_gate_inp.weight", nullptr},
    {"ffn_gate_exps.weight", nullptr},
    {"ffn_up_exps.weight", nullptr},
    {"ffn_down_exps.weight", nullptr},
};

}  // namespace

bool ModelGraph::build(const GgufFile &f, const ModelHyperparams &hp, std::string *err) {
  const auto fail = [&](const std::string &msg) {
    if (err) *err = msg;
    return false;
  };

  if (hp.architecture != "qwen3" && hp.architecture != "qwen3moe") {
    return fail("model graph for architecture '" + hp.architecture +
                "' arrives later in the plan (qwen3 dense + qwen3moe are "
                "P1/P3 scope; qwen3.6/inkling in P5+)");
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
    /* P2: arena layout is the repacked (GPU-wide-load) layout; nbytes is
     * its size. src stays the raw GGUF row stream (mmap). 3D expert
     * tensors are expert-major slices of repacked 2D matrices. */
    const uint64_t k = info.dims.empty() ? 0 : info.dims[0];
    const uint64_t rows = info.dims.size() < 2 ? 1 : info.dims[1];
    const uint64_t exps = info.dims.size() < 3 ? 1 : info.dims[2];
    /* q4_k (type 12) uses the P3.2 PRE-DECODED layout (scales as ready
     * fp32); everything else keeps the P2 repack. */
    const uint64_t rp = info.type == 12
        ? amg::repacked_pre_row_bytes_12(k)
        : (info.type == 14 ? amg::repacked_pre_row_bytes_14(k)
                           : amg::repacked_row_bytes(info.type, k));
    r.nbytes = rp ? rp * rows * exps : info.data_size;
    r.src = f.tensor_data(info);
    if (!info.data_size || !r.src) {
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
  const bool moe = hp.expert_count > 0;
  for (uint32_t l = 0; l < n_layers_; ++l) {
    auto add_layer_list = [&](const LayerTensor *list, size_t n) -> bool {
      for (size_t i = 0; i < n; ++i) {
        std::string name = "blk." + std::to_string(l) + "." + list[i].name;
        auto li = by_name.find(name);
        if (li == by_name.end() && list[i].alt) {
          /* Alternate naming used by some GGUF writers. */
          std::string alt_name = "blk." + std::to_string(l) + "." + list[i].alt;
          li = by_name.find(alt_name);
          if (li != by_name.end()) name = alt_name;
        }
        if (li == by_name.end()) return fail("missing tensor " + name);
        if (!add(*li->second, name.c_str(), false)) return false;
      }
      return true;
    };
    if (!add_layer_list(kAttnTensors, sizeof kAttnTensors / sizeof kAttnTensors[0])) {
      return false;
    }
    if (moe) {
      if (!add_layer_list(kMoeFfnTensors,
                          sizeof kMoeFfnTensors / sizeof kMoeFfnTensors[0])) {
        return false;
      }
    } else {
      if (!add_layer_list(kDenseFfnTensors,
                          sizeof kDenseFfnTensors / sizeof kDenseFfnTensors[0])) {
        return false;
      }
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
    const uint64_t k = t.dims.empty() ? 0 : t.dims[0];
    const uint64_t rows = t.dims.size() < 2 ? 1 : t.dims[1];
    const uint64_t exps = t.dims.size() < 3 ? 1 : t.dims[2];
    /* raw row stride from the GGUF block geometry */
    uint64_t belem = 1, bbytes = 4;
    switch (t.ggml_type) {
      case 0: belem = 1; bbytes = 4; break;
      case 1: belem = 1; bbytes = 2; break;
      case 8: belem = 32; bbytes = 34; break;
      case 12: belem = 256; bbytes = 144; break;
      case 14: belem = 256; bbytes = 210; break;
      default: break;
    }
    const uint64_t raw_stride = k / belem * bbytes;
    const bool pre12 = t.ggml_type == 12;
    const bool pre14 = t.ggml_type == 14;
    const uint64_t rep_stride = pre12
        ? amg::repacked_pre_row_bytes_12(k)
        : (pre14 ? amg::repacked_pre_row_bytes_14(k)
                 : amg::repacked_row_bytes(t.ggml_type, k));
    /* expert slices are expert-major in both layouts */
    const uint64_t raw_slice = raw_stride * rows;
    const uint64_t rep_slice = (rep_stride ? rep_stride : raw_stride) * rows;
    for (uint64_t e = 0; e < exps; ++e) {
      const uint8_t *esrc = t.src + e * raw_slice;
      uint8_t *edst = dst + e * rep_slice;
      if (pre12) {
        for (uint64_t r = 0; r < rows; ++r) {
          amg::repack_row_pre12(esrc + r * raw_stride, edst + r * rep_stride, k);
        }
      } else if (pre14) {
        for (uint64_t r = 0; r < rows; ++r) {
          amg::repack_row_pre14(esrc + r * raw_stride, edst + r * rep_stride, k);
        }
      } else if (rep_stride) {
        for (uint64_t r = 0; r < rows; ++r) {
          repack_row(t.ggml_type, esrc + r * raw_stride, edst + r * rep_stride, k);
        }
      } else {
        std::memcpy(edst, esrc, size_t(t.nbytes) / size_t(exps));
      }
    }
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
  /* P2: arena holds the repacked layout; verify by dequanting raw (mmap)
   * and repacked (arena) rows and comparing exactly -- the repack is a
   * lossless rearrangement, so every float must match bit-for-bit. */
  auto check = [&](const TensorRef &t) -> bool {
    if (t.tied) return true;
    const uint64_t k = t.dims.empty() ? 1 : t.dims[0];
    const uint64_t rows = t.dims.size() < 2 ? 1 : t.dims[1];
    const uint64_t exps = t.dims.size() < 3 ? 1 : t.dims[2];
    if (k < 256 || rows == 0) return true;
    uint64_t belem = 1, bbytes = 4;
    switch (t.ggml_type) {
      case 0: belem = 1; bbytes = 4; break;
      case 1: belem = 1; bbytes = 2; break;
      case 8: belem = 32; bbytes = 34; break;
      case 12: belem = 256; bbytes = 144; break;
      case 14: belem = 256; bbytes = 210; break;
      default: return true;
    }
    const uint64_t raw_stride = k / belem * bbytes;
    const bool pre12 = t.ggml_type == 12;
    const bool pre14 = t.ggml_type == 14;
    const uint64_t rep_stride = pre12
        ? repacked_pre_row_bytes_12(k)
        : (pre14 ? repacked_pre_row_bytes_14(k)
                 : repacked_row_bytes(t.ggml_type, k));
    std::vector<float> a(k), b(k);
    /* sample experts (0, mid, last) x rows (0, mid, last) */
    const uint64_t es[] = {0, exps / 2, exps - 1};
    const uint64_t rs[] = {0, rows / 2, rows - 1};
    for (uint64_t ei = 0; ei < (exps > 1 ? 3u : 1u); ++ei) {
      const uint64_t raw_slice = raw_stride * rows * es[ei];
      const uint64_t rep_slice =
          (rep_stride ? rep_stride : raw_stride) * rows * es[ei];
      for (uint64_t ri = 0; ri < 3; ++ri) {
        const uint64_t r = rs[ri];
        const uint8_t *raw = t.src + raw_slice + r * raw_stride;
        const uint8_t *rep =
            dst_base + t.arena_offset + rep_slice + r * (rep_stride ? rep_stride : raw_stride);
        if (!dequant_row(t.ggml_type, raw, k, a.data())) return false;
        if (pre12) {
          dequant_row_repacked_pre12(rep, k, b.data());
        } else if (pre14) {
          dequant_row_repacked_pre14(rep, k, b.data());
        } else if (rep_stride) {
          dequant_row_repacked(t.ggml_type, rep, k, b.data());
        } else {
          dequant_row(t.ggml_type, rep, k, b.data());
        }
        if (std::memcmp(a.data(), b.data(), size_t(k) * 4) != 0) return false;
      }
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
