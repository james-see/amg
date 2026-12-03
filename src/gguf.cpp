#include "gguf.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace amg {

double GgufValue::as_number() const {
  switch (kind) {
    case UINT:
      return double(u);
    case INT:
      return double(i);
    case FLOAT:
      return f;
    default:
      return 0.0;
  }
}

const std::string *GgufValue::as_string() const {
  return kind == STRING ? &s : nullptr;
}

/* ---- GGML type helpers ------------------------------------------------- */

const char *ggml_type_name(uint32_t t) {
  switch (t) {
    case 0: return "F32";       case 1: return "F16";
    case 2: return "Q4_0";      case 3: return "Q4_1";
    case 4: return "Q4_2";       case 5: return "Q4_3";
    case 6: return "Q5_0";       case 7: return "Q5_1";
    case 8: return "Q8_0";       case 9: return "Q8_1";
    case 10: return "Q2_K";      case 11: return "Q3_K";
    case 12: return "Q4_K";      case 13: return "Q5_K";
    case 14: return "Q6_K";     case 15: return "Q8_K";
    case 16: return "IQ2_XXS";   case 17: return "IQ2_XS";
    case 18: return "IQ3_XXS";   case 19: return "IQ1_S";
    case 20: return "IQ4_NL";    case 21: return "IQ3_S";
    case 22: return "IQ2_S";     case 23: return "IQ4_XS";
    case 24: return "IQ1_M";      case 25: return "BF16";
    default: return "UNKNOWN";
  }
}

bool ggml_type_block(uint32_t t, uint64_t &elems, uint64_t &bytes) {
  switch (t) {
    case 2:  elems = 32;  bytes = 18;  return true;  /* Q4_0 */
    case 3:  elems = 32;  bytes = 22;  return true;  /* Q4_1 */
    case 6:  elems = 32;  bytes = 22;  return true;  /* Q5_0 */
    case 7:  elems = 32;  bytes = 24;  return true;  /* Q5_1 */
    case 8:  elems = 32;  bytes = 34;  return true;  /* Q8_0 */
    case 9:  elems = 32;  bytes = 36;  return true;  /* Q8_1 */
    case 10: elems = 256; bytes = 84;  return true;  /* Q2_K */
    case 11: elems = 256; bytes = 110; return true;  /* Q3_K */
    case 12: elems = 256; bytes = 144; return true;  /* Q4_K */
    case 13: elems = 256; bytes = 176; return true;  /* Q5_K */
    case 14: elems = 256; bytes = 210; return true;  /* Q6_K */
    case 15: elems = 256; bytes = 292; return true;  /* Q8_K */
    default: return false;
  }
}

uint64_t ggml_type_ebytes(uint32_t t) {
  switch (t) {
    case 0: return 4;   /* F32 */
    case 1: return 2;   /* F16 */
    case 25: return 2;  /* BF16 */
    default: return 0;
  }
}

uint64_t ggml_type_tensor_bytes(uint32_t t, uint64_t n) {
  uint64_t elems, bytes;
  if (ggml_type_block(t, elems, bytes)) {
    if (n % elems) return 0; /* malformed for this type */
    return (n / elems) * bytes;
  }
  uint64_t eb = ggml_type_ebytes(t);
  return eb ? n * eb : 0;
}

/* ---- parser ------------------------------------------------------------ */

namespace {

struct Reader {
  const uint8_t *p = nullptr;
  uint64_t size = 0;
  uint64_t pos = 0;

  void need(uint64_t n) const {
    if (pos + n > size) {
      throw std::runtime_error("unexpected end of file at byte " + std::to_string(pos));
    }
  }

  template <typename T>
  T fixed() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, p + pos, sizeof(T));
    pos += sizeof(T);
    return v; /* host assumed little-endian (Apple Silicon) */
  }

  std::string str() {
    uint64_t n = fixed<uint64_t>();
    need(n);
    std::string s(reinterpret_cast<const char *>(p + pos), size_t(n));
    pos += n;
    return s;
  }
};

GgufValue parse_value(Reader &r, uint32_t vtype) {
  GgufValue v;
  switch (vtype) {
    case 0:  v.kind = GgufValue::UINT;   v.u = r.fixed<uint8_t>();  break;
    case 1:  v.kind = GgufValue::INT;    v.i = r.fixed<int8_t>();   break;
    case 2:  v.kind = GgufValue::UINT;   v.u = r.fixed<uint16_t>(); break;
    case 3:  v.kind = GgufValue::INT;    v.i = r.fixed<int16_t>();  break;
    case 4:  v.kind = GgufValue::UINT;   v.u = r.fixed<uint32_t>(); break;
    case 5:  v.kind = GgufValue::INT;    v.i = r.fixed<int32_t>(); break;
    case 6:  v.kind = GgufValue::FLOAT;  v.f = r.fixed<float>();    break;
    case 7:  v.kind = GgufValue::BOOL;   v.b = r.fixed<uint8_t>() != 0; break;
    case 8:  v.kind = GgufValue::STRING; v.s = r.str();            break;
    case 10: v.kind = GgufValue::UINT;   v.u = r.fixed<uint64_t>(); break;
    case 11: v.kind = GgufValue::INT;    v.i = r.fixed<int64_t>(); break;
    case 12: v.kind = GgufValue::FLOAT;  v.f = r.fixed<double>();  break;
    case 9: {
      v.kind = GgufValue::ARRAY;
      uint32_t et = r.fixed<uint32_t>();
      uint64_t cnt = r.fixed<uint64_t>();
      /* guard against corrupt counts; vocab arrays reach ~250K entries. */
      if (cnt > (1ull << 22)) {
        throw std::runtime_error("implausible array count " + std::to_string(cnt));
      }
      v.elem_vtype = et;
      v.arr.resize(size_t(cnt));
      for (uint64_t i = 0; i < cnt; ++i) v.arr[size_t(i)] = parse_value(r, et);
      break;
    }
    default:
      throw std::runtime_error("unknown metadata value type " + std::to_string(vtype));
  }
  return v;
}

uint64_t align_up(uint64_t x, uint64_t a) { return ((x + a - 1) / a) * a; }

}  // namespace

struct GgufFile::Impl {
  const uint8_t *base = nullptr;
  uint64_t size = 0;
  ~Impl() {
    if (base) ::munmap(const_cast<uint8_t *>(base), size);
  }
};

GgufFile::GgufFile() : impl_(std::make_unique<Impl>()) {}
GgufFile::~GgufFile() = default;
GgufFile::GgufFile(GgufFile &&) noexcept = default;
GgufFile &GgufFile::operator=(GgufFile &&) noexcept = default;

uint64_t GgufFile::file_size() const { return impl_->size; }

const uint8_t *GgufFile::data_section() const {
  if (!impl_->base || data_section_offset_ >= impl_->size) return nullptr;
  return impl_->base + data_section_offset_;
}

const uint8_t *GgufFile::tensor_data(const GgufTensorInfo &t) const {
  if (!impl_->base || t.file_offset >= impl_->size) return nullptr;
  if (t.data_size && t.file_offset + t.data_size > impl_->size) return nullptr;
  return impl_->base + t.file_offset;
}

const GgufValue *GgufFile::find_meta(const std::string &key) const {
  for (const auto &m : meta_) {
    if (m.key == key) return &m.value;
  }
  return nullptr;
}

uint64_t GgufFile::meta_u64(const std::string &key, uint64_t def) const {
  const GgufValue *v = find_meta(key);
  if (!v) return def;
  switch (v->kind) {
    case GgufValue::UINT: return v->u;
    case GgufValue::INT:  return v->i > 0 ? uint64_t(v->i) : def;
    case GgufValue::FLOAT: return uint64_t(v->f);
    default: return def;
  }
}

double GgufFile::meta_number(const std::string &key, double def) const {
  const GgufValue *v = find_meta(key);
  return v ? v->as_number() : def;
}

std::string GgufFile::meta_string(const std::string &key, const std::string &def) const {
  const GgufValue *v = find_meta(key);
  return (v && v->kind == GgufValue::STRING) ? v->s : def;
}

GgufFile gguf_parse(const std::string &path, std::string *err) {
  GgufFile f;
  try {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      ::close(fd);
      throw std::runtime_error("fstat failed for " + path);
    }
    const uint64_t sz = uint64_t(st.st_size);
    const uint8_t *base = nullptr;
    if (sz) {
      void *m = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
      ::close(fd); /* the mapping keeps its own reference */
      if (m == MAP_FAILED) throw std::runtime_error("mmap failed for " + path);
      base = static_cast<const uint8_t *>(m);
    } else {
      ::close(fd);
      throw std::runtime_error("empty file: " + path);
    }
    f.impl_->base = base;
    f.impl_->size = sz;

    Reader r{base, sz, 0};

    char magic[4];
    r.need(4);
    std::memcpy(magic, base, 4);
    r.pos += 4;
    if (std::memcmp(magic, "GGUF", 4) != 0) {
      throw std::runtime_error("bad magic (expected GGUF) -- not a GGUF file");
    }

    f.version_ = r.fixed<uint32_t>();
    if (f.version_ < 2 || f.version_ > 3) {
      throw std::runtime_error("unsupported GGUF version " + std::to_string(f.version_) +
                               " (v1 is legacy and rejected)");
    }

    f.tensor_count_ = r.fixed<uint64_t>();
    uint64_t nkv = r.fixed<uint64_t>();
    if (f.tensor_count_ > (1ull << 20) || nkv > (1ull << 16)) {
      throw std::runtime_error("implausible counts (tensors=" +
                               std::to_string(f.tensor_count_) + ", kv=" + std::to_string(nkv) + ")");
    }

    f.meta_.reserve(size_t(nkv));
    for (uint64_t i = 0; i < nkv; ++i) {
      GgufMeta m;
      m.key = r.str();
      uint32_t vt = r.fixed<uint32_t>();
      m.value = parse_value(r, vt);
      f.meta_.push_back(std::move(m));
    }

    if (const GgufValue *a = f.find_meta("general.alignment")) {
      uint64_t al = a->as_number();
      f.alignment_ = al ? al : 32;
    }

    f.tensors_.reserve(size_t(f.tensor_count_));
    for (uint64_t i = 0; i < f.tensor_count_; ++i) {
      GgufTensorInfo t;
      t.name = r.str();
      uint32_t nd = r.fixed<uint32_t>();
      if (nd == 0 || nd > 4) {
        throw std::runtime_error("tensor '" + t.name + "' has bad dim count " + std::to_string(nd));
      }
      uint64_t nelem = 1;
      for (uint32_t d = 0; d < nd; ++d) {
        uint64_t dim = r.fixed<uint64_t>();
        if (!dim) throw std::runtime_error("tensor '" + t.name + "' has a zero dim");
        t.dims.push_back(dim);
        nelem *= dim;
      }
      t.type = r.fixed<uint32_t>();
      t.rel_offset = r.fixed<uint64_t>();
      t.n_elements = nelem;
      f.tensors_.push_back(std::move(t));
    }

    f.data_section_offset_ = align_up(r.pos, f.alignment_);

    for (auto &t : f.tensors_) {
      if (t.rel_offset % f.alignment_) {
        throw std::runtime_error("tensor '" + t.name + "' offset not aligned to " +
                                 std::to_string(f.alignment_));
      }
      t.file_offset = f.data_section_offset_ + t.rel_offset;
      uint64_t tsz = ggml_type_tensor_bytes(t.type, t.n_elements);
      t.data_size = tsz;
      if (tsz && t.file_offset + tsz > sz) {
        throw std::runtime_error("tensor '" + t.name + "' data runs past end of file");
      }
    }
    return f;
  } catch (const std::exception &e) {
    if (err) *err = e.what();
    return GgufFile{}; /* empty: version 0 */
  }
}

}  // namespace amg
