/* P1.2 tokenizer tests: synthetic byte-level-BPE fixture (256 alphabet
 * chars + merge ladder + a control token), checked through pretokenize,
 * BPE merges, specials, and byte-level roundtrips (incl. invalid UTF-8).
 */
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "gguf_writer.hpp"
#include "tokenizer.hpp"

static int g_failures = 0;

#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                     \
    }                                                                   \
  } while (0)

#define CHECK_EQ_STR(a, b)                                              \
  do {                                                                  \
    if (std::string(a) != std::string(b)) {                             \
      std::fprintf(stderr, "FAIL %s:%d: %s == %s\n  got:  [%s]\n  want: [%s]\n", \
                   __FILE__, __LINE__, #a, #b, std::string(a).c_str(),  \
                   std::string(b).c_str());                             \
      ++g_failures;                                                     \
    }                                                                   \
  } while (0)

/* Same construction as Tokenizer's byte maps (GPT-2 byte-level alphabet). */
static std::string byte_char(uint8_t b) {
  static std::vector<std::string> table;
  if (table.empty()) {
    std::vector<bool> in_bs(256, false);
    for (int c = '!'; c <= '~'; ++c) in_bs[size_t(c)] = true;
    for (int c = 0xA1; c <= 0xAC; ++c) in_bs[size_t(c)] = true;
    for (int c = 0xAE; c <= 0xFF; ++c) in_bs[size_t(c)] = true;
    int n = 0;
    for (int bb = 0; bb < 256; ++bb) {
      uint32_t cp = in_bs[size_t(bb)] ? uint32_t(bb) : uint32_t(256 + n++);
      std::string ch;
      if (cp < 0x80) {
        ch = char(cp);
      } else if (cp < 0x800) {
        ch += char(0xC0 | (cp >> 6));
        ch += char(0x80 | (cp & 0x3F));
      } else {
        ch += char(0xE0 | (cp >> 12));
        ch += char(0x80 | ((cp >> 6) & 0x3F));
        ch += char(0x80 | (cp & 0x3F));
      }
      table.push_back(ch);
    }
  }
  return table[b];
}

static void write_fixture(const char *path) {
  amg::GgufWriter w;
  w.kv_string("tokenizer.ggml.model", "gpt2");
  w.kv_string("general.architecture", "qwen3");

  std::vector<std::string> tokens;
  std::vector<uint32_t> types;
  for (int b = 0; b < 256; ++b) {
    tokens.push_back(byte_char(uint8_t(b)));
    types.push_back(1); /* NORMAL */
  }
  auto add = [&](const std::string &t, uint32_t type) {
    tokens.push_back(t);
    types.push_back(type);
  };
  add("th", 1);        /* 256 */
  add("the", 1);       /* 257 */
  add("Ġt", 1);        /* 258 */
  add("Ġthe", 1);      /* 259 */
  add("<|test|>", 3);  /* 260: CONTROL */
  add("Ġth", 1);       /* 261 */
  w.kv_array_string("tokenizer.ggml.tokens", tokens);
  w.kv_array_string("tokenizer.ggml.merges",
                   {"Ġ t", "Ġt h", "Ġth e", "t h", "th e"});
  w.kv_array_u32("tokenizer.ggml.token_type", types);
  w.kv_u32("tokenizer.ggml.eos_token_id", 260);
  w.tensor("token_embd.weight", 0, {64, 32}, std::vector<uint8_t>(64 * 32 * 4, 0));
  w.tensor("output_norm.weight", 0, {64}, std::vector<uint8_t>(64 * 4, 0));

  const std::vector<uint8_t> bytes = w.finalize();
  FILE *fp = std::fopen(path, "wb");
  std::fwrite(bytes.data(), 1, bytes.size(), fp);
  std::fclose(fp);
}

static std::vector<std::string> pre(const std::string &s) {
  return amg::Tokenizer::pretokenize(s);
}

int main() {
  const char *path = "amg_test_tok.gguf";
  write_fixture(path);

  std::string err;
  amg::GgufFile f = amg::gguf_parse(path, &err);
  CHECK(err.empty());

  amg::Tokenizer tok;
  CHECK(tok.build(f, &err));
  CHECK(err.empty());
  CHECK(tok.vocab_size() == 262);
  CHECK(tok.eos_id() == 260);
  CHECK(tok.is_control(260));
  CHECK(!tok.is_control(0));

  /* ---- pretokenizer ---- */
  CHECK_EQ_STR(pre("the cat")[0], "the");
  CHECK_EQ_STR(pre("the cat")[1], " cat");

  {
    const auto p = pre("Hello, world!");
    CHECK(p.size() == 4);
    CHECK_EQ_STR(p[0], "Hello");
    CHECK_EQ_STR(p[1], ",");
    CHECK_EQ_STR(p[2], " world");
    CHECK_EQ_STR(p[3], "!");
  }
  {
    const auto p = pre("don't stop");
    CHECK(p.size() == 3);
    CHECK_EQ_STR(p[0], "don");
    CHECK_EQ_STR(p[1], "'t");
    CHECK_EQ_STR(p[2], " stop");
  }
  {
    const auto p = pre("a  b"); /* r50k backtracking: " ", then " b" */
    CHECK(p.size() == 3);
    CHECK_EQ_STR(p[0], "a");
    CHECK_EQ_STR(p[1], " ");
    CHECK_EQ_STR(p[2], " b");
  }
  {
    const auto p = pre(" \nhello");
    CHECK(p.size() == 2);
    CHECK_EQ_STR(p[0], " \n");
    CHECK_EQ_STR(p[1], "hello");
  }
  {
    const auto p = pre("(hello");
    CHECK(p.size() == 1);
    CHECK_EQ_STR(p[0], "(hello");
  }
  {
    const auto p = pre("12345");
    CHECK(p.size() == 1); /* digit-run policy (validated vs ground truth) */
    CHECK_EQ_STR(p[0], "12345");
  }

  /* ---- BPE ---- */
  {
    const std::vector<int32_t> ids = tok.encode("the");
    CHECK(ids.size() == 1 && ids[0] == 257);
  }
  {
    const std::vector<int32_t> ids = tok.encode(" the");
    CHECK(ids.size() == 1 && ids[0] == 259);
  }
  {
    const std::vector<int32_t> ids = tok.encode("th");
    CHECK(ids.size() == 1 && ids[0] == 256);
  }

  /* ---- specials + decode ---- */
  {
    const std::vector<int32_t> ids = tok.encode("x<|test|>y");
    bool has_special = false;
    for (int32_t id : ids) has_special |= (id == 260);
    CHECK(has_special);
    CHECK_EQ_STR(tok.decode(ids), "xy");
  }

  /* ---- byte-level roundtrips (incl. non-ASCII and invalid UTF-8) ---- */
  const std::string cases[] = {
      "hello world",
      "don't stop 123!",
      "café naïve résumé",
      "\xe4\xb8\xad\xe6\x96\x87",             /* 中文 */
      "\xf0\x9f\x9a\x80 emoji",               /* 🚀 */
      "a\n\nb  c\t d",
      "\xff\xfe raw bytes",
      "tabs\tand\tspaces   trail ",
  };
  for (const std::string &s : cases) {
    const std::string rt = tok.decode(tok.encode(s));
    if (rt != s) {
      std::fprintf(stderr, "FAIL roundtrip: [%s] -> [%s]\n", s.c_str(), rt.c_str());
      ++g_failures;
    }
  }

  std::remove(path);

  if (g_failures) {
    std::fprintf(stderr, "test_tokenizer: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("test_tokenizer: all checks passed\n");
  return 0;
}
