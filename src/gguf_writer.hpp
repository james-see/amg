/* Minimal GGUF writer for amg: builds synthetic model files for tests and
 * CLI demos (`amg demo-fixture`). Emits the same layout gguf_parse reads.
 *
 * Supported value types here: string, u32, u64, f32, bool, array-of-string.
 * That is enough for realistic llama.cpp-style model metadata.
 */
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace amg {

class GgufWriter {
 public:
  explicit GgufWriter(uint32_t version = 3) : version_(version) {}

  void kv_string(const std::string &k, const std::string &v) {
    std::vector<uint8_t> raw;
    put_u64(raw, v.size());
    raw.insert(raw.end(), v.begin(), v.end());
    add(k, 8, std::move(raw));
  }
  void kv_u32(const std::string &k, uint32_t v) {
    std::vector<uint8_t> raw;
    put_u32(raw, v);
    add(k, 4, std::move(raw));
  }
  void kv_u64(const std::string &k, uint64_t v) {
    std::vector<uint8_t> raw;
    put_u64(raw, v);
    add(k, 10, std::move(raw));
  }
  void kv_f32(const std::string &k, float v) {
    std::vector<uint8_t> raw;
    put_f32(raw, v);
    add(k, 6, std::move(raw));
  }
  void kv_bool(const std::string &k, bool v) {
    std::vector<uint8_t> raw;
    raw.push_back(v ? 1 : 0);
    add(k, 7, std::move(raw));
  }
  void kv_array_string(const std::string &k, const std::vector<std::string> &vs) {
    std::vector<uint8_t> raw;
    put_u32(raw, 8); /* element vtype: STRING */
    put_u64(raw, vs.size());
    for (const auto &s : vs) {
      put_u64(raw, s.size());
      raw.insert(raw.end(), s.begin(), s.end());
    }
    add(k, 9, std::move(raw));
  }
  void kv_array_u32(const std::string &k, const std::vector<uint32_t> &vs) {
    std::vector<uint8_t> raw;
    put_u32(raw, 4); /* element vtype: UINT32 */
    put_u64(raw, vs.size());
    for (uint32_t v : vs) put_u32(raw, v);
    add(k, 9, std::move(raw));
  }

  void tensor(const std::string &name, uint32_t ggml_type, std::vector<uint64_t> dims,
              std::vector<uint8_t> data) {
    tensors_.push_back(Tensor{name, ggml_type, std::move(dims), std::move(data), 0});
  }

  std::vector<uint8_t> finalize(uint64_t alignment = 32) {
    /* Compute relative offsets for the data section first: tensors are laid
     * out in insertion order, each aligned to `alignment`. */
    uint64_t cursor = 0;
    for (auto &t : tensors_) {
      uint64_t off = align_up(cursor, alignment);
      t.rel_offset = off;
      cursor = off + t.data.size();
    }

    std::vector<uint8_t> out;
    out.reserve(16 * 1024);
    const char magic[4] = {'G', 'G', 'U', 'F'};
    out.insert(out.end(), magic, magic + 4);
    put_u32(out, version_);
    put_u64(out, tensors_.size());
    put_u64(out, kvs_.size());

    for (const auto &kv : kvs_) {
      put_u64(out, kv.key.size());
      out.insert(out.end(), kv.key.begin(), kv.key.end());
      put_u32(out, kv.vtype);
      out.insert(out.end(), kv.raw.begin(), kv.raw.end());
    }

    for (const auto &t : tensors_) {
      put_u64(out, t.name.size());
      out.insert(out.end(), t.name.begin(), t.name.end());
      put_u32(out, uint32_t(t.dims.size()));
      for (uint64_t d : t.dims) put_u64(out, d);
      put_u32(out, t.type);
      put_u64(out, t.rel_offset);
    }

    /* Pad out to the data section, then drop tensor bytes at their offsets. */
    while (out.size() % alignment) out.push_back(0);
    const uint64_t data_start = out.size();
    for (const auto &t : tensors_) {
      out.resize(size_t(data_start + t.rel_offset), 0);
      out.insert(out.end(), t.data.begin(), t.data.end());
    }
    return out;
  }

 private:
  struct Kv {
    std::string key;
    uint32_t vtype;
    std::vector<uint8_t> raw;
  };
  struct Tensor {
    std::string name;
    uint32_t type;
    std::vector<uint64_t> dims;
    std::vector<uint8_t> data;
    uint64_t rel_offset;
  };

  static uint64_t align_up(uint64_t x, uint64_t a) { return ((x + a - 1) / a) * a; }
  static void put_u32(std::vector<uint8_t> &v, uint32_t x) {
    uint8_t b[4];
    std::memcpy(b, &x, 4);
    v.insert(v.end(), b, b + 4);
  }
  static void put_u64(std::vector<uint8_t> &v, uint64_t x) {
    uint8_t b[8];
    std::memcpy(b, &x, 8);
    v.insert(v.end(), b, b + 8);
  }
  static void put_f32(std::vector<uint8_t> &v, float x) {
    uint8_t b[4];
    std::memcpy(b, &x, 4);
    v.insert(v.end(), b, b + 4);
  }
  void add(std::string key, uint32_t vtype, std::vector<uint8_t> raw) {
    kvs_.push_back(Kv{std::move(key), vtype, std::move(raw)});
  }

  uint32_t version_;
  std::vector<Kv> kvs_;
  std::vector<Tensor> tensors_;
};

}  // namespace amg
