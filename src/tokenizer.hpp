/* P1.2: byte-level BPE tokenizer (GPT-2/Qwen family) built from GGUF
 * metadata (tokenizer.ggml.model == "gpt2", pre == "qwen2"-style).
 *
 * encode: text -> special-token scan -> pretokenize (alternation scanner
 * matching the Qwen regex, no regex engine) -> BPE merges per pretoken.
 * decode: ids -> alphabet chars -> raw bytes (control tokens skipped).
 *
 * The pretokenizer is refined against Ollama /api/tokenize ground truth
 * (bench/tokenize_diff.py); quirks are deliberate and documented inline.
 */
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf.hpp"

namespace amg {

class Tokenizer {
 public:
  /* Load vocab, merges, token types, specials from the parsed GGUF.
   * Only the "gpt2" (byte-level BPE) family is supported for now. */
  bool build(const GgufFile &f, std::string *err);

  /* Encode text; special (control) tokens occurring in the text are
   * recognized as single tokens. */
  std::vector<int32_t> encode(const std::string &text) const;

  /* Decode ids to raw text; control tokens are skipped. */
  std::string decode(const std::vector<int32_t> &ids) const;

  uint32_t vocab_size() const { return uint32_t(tokens_.size()); }
  const std::string &token_text(int32_t id) const { return tokens_[size_t(id)]; }
  int32_t token_id(const std::string &s) const;
  int32_t eos_id() const { return eos_id_; }
  bool is_control(int32_t id) const;

  /* Qwen-style pretokenizer: splits text into BPE-sized chunks.
   * Exposed for tests and debugging. */
  static std::vector<std::string> pretokenize(const std::string &text);

 private:
  static constexpr uint8_t kNormal = 1, kUnknown = 2, kControl = 3,
                           kByte = 4, kUserDefined = 5;

  /* One BPE word (a pretoken) -> token ids. */
  std::vector<int32_t> encode_word(const std::string &word) const;

  std::vector<std::string> tokens_;
  std::vector<uint8_t> types_;
  std::unordered_map<std::string, int32_t> str_to_id_;
  std::unordered_map<std::string, int32_t> merge_rank_; /* "a b" -> rank */
  std::vector<std::pair<std::string, int32_t>> specials_; /* text -> id */
  int32_t eos_id_ = -1;

  /* GPT-2 byte-level alphabet: byte <-> unicode char (UTF-8 encoded). */
  std::string byte_to_char_[256];
  std::unordered_map<std::string, uint8_t> char_to_byte_;

  void build_byte_maps();
};

}  // namespace amg
