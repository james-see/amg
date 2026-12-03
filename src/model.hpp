/* P1.1: model graph -- binds a parsed GGUF to the unified arena.
 *
 * Maps llama.cpp tensor names to arena slots (v0: qwen3 dense), computes
 * the repacked weights layout, and provides repack (mmap -> arena) with
 * spot verification. Byte-identical layout for now; swizzled/tiled repack
 * per-kernel arrives with P2.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "model_plan.hpp"

namespace amg {

struct TensorRef {
  std::string name;         /* GGUF tensor name */
  uint32_t ggml_type = 0;
  std::vector<uint64_t> dims;
  uint64_t nbytes = 0;        /* bytes in the arena (== on-disk bytes, v0) */
  uint64_t arena_offset = 0;  /* offset within the weights region */
  const uint8_t *src = nullptr; /* pointer into the mmap (before repack) */
  uint8_t *dst = nullptr;       /* arena pointer (set by repack) */
  bool tied = false;            /* aliased tensor (e.g. output == token_embd) */
};

class ModelGraph {
 public:
  /* Build the execution graph for the parsed file. v0 supports the qwen3
   * dense architecture; other architectures fail with a phase note.
   * Enforces: every required tensor present, known size, valid bounds. */
  bool build(const GgufFile &f, const ModelHyperparams &hp, std::string *err);

  const std::vector<TensorRef> &tensors() const { return tensors_; }
  const TensorRef *find(const std::string &name) const;
  /* Weights-region bytes (64KiB-aligned). */
  uint64_t weights_bytes() const { return weights_bytes_; }
  uint32_t n_layers() const { return n_layers_; }
  uint64_t n_tensors() const { return tensors_.size(); }

  /* Copy every tensor into the weights region at dst_base. Returns bytes
   * copied. Tied tensors are skipped (aliased). */
  uint64_t repack(uint8_t *dst_base, std::string *err) const;

  /* Spot-verify a few tensors' first/last 64 bytes against the mmap. */
  bool verify(const uint8_t *dst_base, std::string *err) const;

 private:
  std::vector<TensorRef> tensors_;
  uint64_t weights_bytes_ = 0;
  uint32_t n_layers_ = 0;
};

}  // namespace amg
