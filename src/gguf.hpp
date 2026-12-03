/* From-scratch GGUF (GGML Universal File) reader for amg.
 *
 * P0 scope: parse header + metadata + tensor directory; mmap tensor data.
 * The parser is generic over all GGML tensor types; the *acceptance policy*
 * (which types amg can actually ingest) lives in model_plan.hpp.
 *
 * Format reference: ggml-org/gguf.md (v2/v3). v1 files are rejected.
 */
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace amg {

/* A metadata value. All unsigned widths widen into `u`, signed into `i`,
 * floats into `f`. Arrays hold their elements plus the element vtype. */
struct GgufValue {
  enum Kind : uint8_t { UINT, INT, FLOAT, BOOL, STRING, ARRAY };
  Kind kind = UINT;
  uint64_t u = 0;
  int64_t i = 0;
  double f = 0.0;
  bool b = false;
  std::string s;
  std::vector<GgufValue> arr;
  uint32_t elem_vtype = 0; /* for ARRAY: element metadata value type */

  double as_number() const;             /* UINT | INT | FLOAT, else 0 */
  const std::string *as_string() const; /* STRING, else nullptr */
};

struct GgufMeta {
  std::string key;
  GgufValue value;
};

struct GgufTensorInfo {
  std::string name;
  uint32_t type = 0;          /* GGML tensor type enum value */
  std::vector<uint64_t> dims; /* dims[0] = innermost (ne[0]) */
  uint64_t n_elements = 0;
  uint64_t rel_offset = 0;    /* offset relative to the data section (file) */
  uint64_t file_offset = 0;   /* absolute offset in the file (computed) */
  uint64_t data_size = 0;     /* bytes spanned (0 = unknown type, unvalidated) */
};

class GgufFile {
 public:
  GgufFile();
  ~GgufFile();
  GgufFile(GgufFile &&) noexcept;
  GgufFile &operator=(GgufFile &&) noexcept;

  uint32_t version() const { return version_; }
  uint64_t tensor_count() const { return tensor_count_; }
  uint64_t alignment() const { return alignment_; }
  uint64_t data_section_offset() const { return data_section_offset_; }
  uint64_t file_size() const;

  const std::vector<GgufMeta> &metadata() const { return meta_; }
  const std::vector<GgufTensorInfo> &tensors() const { return tensors_; }

  /* Pointer to the tensor-data section inside the read-only mapping. */
  const uint8_t *data_section() const;
  /* Pointer to a tensor's bytes inside the mapping, or nullptr if out of
   * range. Valid while the GgufFile is alive. */
  const uint8_t *tensor_data(const GgufTensorInfo &t) const;

  const GgufValue *find_meta(const std::string &key) const;
  /* Numeric lookups (UINT/INT/FLOAT), widened/converted. */
  uint64_t meta_u64(const std::string &key, uint64_t def = 0) const;
  double meta_number(const std::string &key, double def = 0.0) const;
  std::string meta_string(const std::string &key, const std::string &def = {}) const;

 private:
  friend GgufFile gguf_parse(const std::string &path, std::string *err);
  struct Impl;
  std::unique_ptr<Impl> impl_;
  uint32_t version_ = 0;
  uint64_t tensor_count_ = 0;
  uint64_t alignment_ = 32;
  uint64_t data_section_offset_ = 0;
  std::vector<GgufMeta> meta_;
  std::vector<GgufTensorInfo> tensors_;
};

/* Parse a GGUF file (mmap'd, read-only). On failure returns an empty file
 * (version 0) and writes a message to *err. */
GgufFile gguf_parse(const std::string &path, std::string *err);

/* ---- GGML tensor type helpers ---- */

/* Common name ("Q4_K", "Q8_0", ...) or "UNKNOWN". */
const char *ggml_type_name(uint32_t type);

/* For block-quantized types: elements per block, bytes per block. */
bool ggml_type_block(uint32_t type, uint64_t &elems, uint64_t &bytes);

/* Element size in bytes for simple types (F32/F16/BF16), else 0. */
uint64_t ggml_type_ebytes(uint32_t type);

/* Total bytes a tensor of this type spans for n_elements (0 if unknown). */
uint64_t ggml_type_tensor_bytes(uint32_t type, uint64_t n_elements);

}  // namespace amg
