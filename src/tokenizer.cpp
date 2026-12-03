#include "tokenizer.hpp"

#include <algorithm>
#include <cstring>

namespace amg {

/* ---- codepoint classification (whitelists; anything non-space, non-digit
 * that is not listed here classifies as Other). Refined against Ollama
 * ground truth via bench/tokenize_diff.py. ----------------------------- */

namespace {

struct Cp {
  uint32_t v;
  size_t len;
};

/* Decode one UTF-8 codepoint at pos; invalid bytes decode as themselves. */
Cp decode_utf8(const std::string &s, size_t pos) {
  const uint8_t c = uint8_t(s[pos]);
  if (c < 0x80) return {c, 1};
  const auto cont = [&](size_t i) { return i < s.size() && (uint8_t(s[i]) & 0xC0) == 0x80; };
  if ((c & 0xE0) == 0xC0 && cont(pos + 1)) {
    return {(uint32_t(c & 0x1F) << 6) | (uint8_t(s[pos + 1]) & 0x3F), 2};
  }
  if ((c & 0xF0) == 0xE0 && cont(pos + 1) && cont(pos + 2)) {
    return {(uint32_t(c & 0x0F) << 12) | (uint32_t(uint8_t(s[pos + 1]) & 0x3F) << 6) |
                (uint8_t(s[pos + 2]) & 0x3F),
            3};
  }
  if ((c & 0xF8) == 0xF0 && cont(pos + 1) && cont(pos + 2) && cont(pos + 3)) {
    return {(uint32_t(c & 0x07) << 18) | (uint32_t(uint8_t(s[pos + 1]) & 0x3F) << 12) |
                (uint32_t(uint8_t(s[pos + 2]) & 0x3F) << 6) | (uint8_t(s[pos + 3]) & 0x3F),
            4};
  }
  return {c, 1}; /* invalid byte: treat as a single "character" */
}

bool in_range(uint32_t cp, uint32_t lo, uint32_t hi) { return cp >= lo && cp <= hi; }

bool is_digit_cp(uint32_t cp) {
  if (cp >= '0' && cp <= '9') return true;
  return in_range(cp, 0xFF10, 0xFF19) ||  /* fullwidth */
         in_range(cp, 0x0660, 0x0669) ||  /* arabic-indic */
         in_range(cp, 0x06F0, 0x06F9) ||  /* ext arabic-indic */
         in_range(cp, 0x0966, 0x096F) ||  /* devanagari */
         in_range(cp, 0x0E50, 0x0E59) ||  /* thai */
         in_range(cp, 0xFF10, 0xFF19);
}

bool is_space_cp(uint32_t cp) {
  if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f') return true;
  return cp == 0x00A0 || cp == 0x1680 || in_range(cp, 0x2000, 0x200A) ||
         cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
         cp == 0x3000;
}

bool is_letter_cp(uint32_t cp) {
  if (cp >= 'A' && cp <= 'Z') return true;
  if (cp >= 'a' && cp <= 'z') return true;
  if (in_range(cp, 0xC0, 0xFF) && cp != 0xD7 && cp != 0xF7) return true;
  if (in_range(cp, 0x100, 0x24F)) return true;   /* latin extended */
  if (in_range(cp, 0x0370, 0x03FF)) return true; /* greek */
  if (in_range(cp, 0x0400, 0x04FF)) return true; /* cyrillic */
  if (in_range(cp, 0x0531, 0x058F)) return true; /* armenian */
  if (in_range(cp, 0x0590, 0x05FF)) return true; /* hebrew */
  if (in_range(cp, 0x0600, 0x06FF)) return true; /* arabic letters */
  if (in_range(cp, 0x0900, 0x097F)) return true; /* devanagari */
  if (in_range(cp, 0x0E00, 0x0E7F)) return true; /* thai */
  if (in_range(cp, 0x3040, 0x30FF)) return true;  /* kana */
  if (in_range(cp, 0x3400, 0x4DBF)) return true; /* CJK ext A */
  if (in_range(cp, 0x4E00, 0x9FFF)) return true; /* CJK unified */
  if (in_range(cp, 0xAC00, 0xD7AF)) return true; /* hangul */
  if (in_range(cp, 0xF900, 0xFAFF)) return true; /* CJK compat */
  if (in_range(cp, 0x20000, 0x2A6DF)) return true;
  return false;
}

enum class Cat { Space, Cr, Lf, Digit, Letter, Other };

Cat categorize(uint32_t cp) {
  if (cp == '\n') return Cat::Lf;
  if (cp == '\r') return Cat::Cr;
  if (is_space_cp(cp)) return Cat::Space;
  if (is_digit_cp(cp)) return Cat::Digit;
  if (is_letter_cp(cp)) return Cat::Letter;
  return Cat::Other;
}

bool is_contraction_at(const std::string &s, size_t pos, size_t &len) {
  if (s[pos] != '\'') return false;
  const auto lower = [&](size_t i) { return char(std::tolower(uint8_t(s[i]))); };
  /* two-char: 's 't 'm 'd */
  if (pos + 1 < s.size()) {
    const char c = lower(pos + 1);
    if (c == 's' || c == 't' || c == 'm' || c == 'd') {
      len = 2;
      return true;
    }
    /* three-char: 're 've 'll */
    if (pos + 2 < s.size()) {
      const char c2 = lower(pos + 2);
      if ((c == 'r' && c2 == 'e') || (c == 'v' && c2 == 'e') ||
          (c == 'l' && c2 == 'l')) {
        len = 3;
        return true;
      }
    }
  }
  return false;
}

}  // namespace

/* ---- pretokenizer: the Qwen regex, simulated --------------------------
 * (?i:'s|'t|'re|'ve|'m|'ll|'d)                     contractions
 * [^\r\n\p{L}\p{N}]?\p{L}+                          word (single-char prefix)
 * \p{N}+                                            number run
 * ` ?[^\s\p{L}\p{N}]+[\r\n]*`                        punct run (+leading space, +newlines)
 * `\s*[\r\n]+`                                      newline run (+preceding spaces)
 * `\s+(?!\S)` / `\s+`                               space runs (last space glues fwd)
 * Alternation is ordered exactly like the regex, including the
 * leave-last-space-for-next-token backtracking behavior.
 * --------------------------------------------------------------------- */

std::vector<std::string> Tokenizer::pretokenize(const std::string &text) {
  std::vector<std::string> out;
  const size_t n = text.size();
  size_t i = 0;
  auto emit = [&](size_t from, size_t to) {
    if (to > from) out.emplace_back(text, from, to - from);
  };
  while (i < n) {
    const Cp c0 = decode_utf8(text, i);

    /* A1: contractions */
    {
      size_t clen;
      if (is_contraction_at(text, i, clen)) {
        emit(i, i + clen);
        i += clen;
        continue;
      }
    }

    /* A2: [^\r\n L N]? \p{L}+ */
    {
      size_t start = i;
      size_t j = i;
      const Cat c0cat = categorize(c0.v);
      if ((c0cat == Cat::Space || c0cat == Cat::Other) && c0.v != '\r' &&
          c0.v != '\n') {
        /* candidate prefix: must be followed by at least one letter */
        const Cp c1 = decode_utf8(text, i + c0.len);
        if (j + c0.len < n && categorize(c1.v) == Cat::Letter) {
          j += c0.len;
        }
      }
      if (j == start) {
        /* no prefix taken; is the current char a letter? */
        if (c0cat == Cat::Letter) {
          j += c0.len;
        }
      }
      if (j > start) {
        /* consume the letter run */
        while (j < n) {
          const Cp c = decode_utf8(text, j);
          if (categorize(c.v) != Cat::Letter) break;
          j += c.len;
        }
        emit(start, j);
        i = j;
        continue;
      }
    }

    /* A3: \p{N}+ */
    if (categorize(c0.v) == Cat::Digit) {
      size_t j = i + c0.len;
      while (j < n) {
        const Cp c = decode_utf8(text, j);
        if (categorize(c.v) != Cat::Digit) break;
        j += c.len;
      }
      emit(i, j);
      i = j;
      continue;
    }

    /* A4: ` ?[^\s\p{L}\p{N}]+[\r\n]*` */
    {
      size_t j = i;
      if (c0.v == ' ') j += 1; /* optional leading space only */
      bool any = false;
      while (j < n) {
        const Cp c = decode_utf8(text, j);
        const Cat cat = categorize(c.v);
        if (cat == Cat::Space || cat == Cat::Cr || cat == Cat::Lf) break;
        if (cat == Cat::Digit || cat == Cat::Letter) break;
        j += c.len;
        any = true;
      }
      if (any) {
        while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
        emit(i, j);
        i = j;
        continue;
      }
    }

    /* A5: \s* [\r\n]+ */
    {
      size_t j = i;
      while (j < n) {
        const Cp c = decode_utf8(text, j);
        if (categorize(c.v) != Cat::Space && c.v != '\r' && c.v != '\n') break;
        j += c.len;
      }
      /* j = end of the whitespace run; count newlines */
      bool has_nl = false;
      for (size_t k = i; k < j; ++k) {
        if (text[k] == '\r' || text[k] == '\n') {
          has_nl = true;
          break;
        }
      }
      if (has_nl) {
        /* spaces before the FIRST newline belong to the newline run */
        size_t k = i;
        while (k < n && text[k] != '\r' && text[k] != '\n') {
          const Cp c = decode_utf8(text, k);
          if (categorize(c.v) != Cat::Space) break;
          k += c.len;
        }
        /* consume the maximal \r\n run */
        size_t m = k;
        while (m < n && (text[m] == '\r' || text[m] == '\n')) ++m;
        emit(i, m);
        i = m;
        continue;
      }
      /* pure space run: A6/A7 */
      if (j > i) {
        /* if followed by non-space and the last char is a plain space,
         * leave it for the next token's optional prefix */
        if (j < n && j - i >= 2 && text[j - 1] == ' ') {
          emit(i, j - 1);
          i = j - 1;
          continue;
        }
        emit(i, j);
        i = j;
        continue;
      }
    }

    /* unreachable: every category is covered above */
    emit(i, i + c0.len);
    i += c0.len;
  }
  return out;
}

/* ---- Tokenizer --------------------------------------------------------- */

void Tokenizer::build_byte_maps() {
  std::vector<int> bs;
  for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
  std::vector<bool> in_bs(256, false);
  for (int b : bs) in_bs[b] = true;

  int n = 0;
  for (int b = 0; b < 256; ++b) {
    uint32_t cp;
    if (in_bs[b]) {
      cp = uint32_t(b);
    } else {
      cp = 256 + n;
      ++n;
    }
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
    byte_to_char_[b] = ch;
    char_to_byte_[ch] = uint8_t(b);
  }
}

int32_t Tokenizer::token_id(const std::string &s) const {
  auto it = str_to_id_.find(s);
  return it == str_to_id_.end() ? -1 : it->second;
}

bool Tokenizer::is_control(int32_t id) const {
  return id >= 0 && size_t(id) < types_.size() && types_[size_t(id)] == kControl;
}

bool Tokenizer::build(const GgufFile &f, std::string *err) {
  const auto fail = [&](const std::string &msg) {
    if (err) *err = msg;
    return false;
  };

  const std::string model = f.meta_string("tokenizer.ggml.model");
  if (model != "gpt2") {
    return fail("unsupported tokenizer model '" + model +
                "' (only byte-level BPE 'gpt2' is implemented)");
  }

  const GgufValue *toks = f.find_meta("tokenizer.ggml.tokens");
  const GgufValue *merges = f.find_meta("tokenizer.ggml.merges");
  const GgufValue *types = f.find_meta("tokenizer.ggml.token_type");
  if (!toks || toks->kind != GgufValue::ARRAY || toks->arr.empty()) {
    return fail("missing tokenizer.ggml.tokens");
  }
  if (!merges || merges->kind != GgufValue::ARRAY) {
    return fail("missing tokenizer.ggml.merges");
  }

  build_byte_maps();

  tokens_.clear();
  types_.assign(toks->arr.size(), kNormal);
  str_to_id_.clear();
  specials_.clear();
  tokens_.reserve(toks->arr.size());
  for (size_t id = 0; id < toks->arr.size(); ++id) {
    const std::string &t = toks->arr[id].s;
    tokens_.push_back(t);
    str_to_id_[t] = int32_t(id);
  }
  if (types && types->kind == GgufValue::ARRAY) {
    for (size_t id = 0; id < types->arr.size() && id < types_.size(); ++id) {
      types_[id] = uint8_t(std::max<int64_t>(0, types->arr[id].as_number()));
    }
  }
  /* Specials: control tokens with visible text (e.g. <|im_start|>). */
  for (size_t id = 0; id < tokens_.size(); ++id) {
    if (types_[id] == kControl && tokens_[id].size() >= 2 &&
        tokens_[id].find('<') != std::string::npos) {
      specials_.push_back({tokens_[id], int32_t(id)});
    }
  }
  /* Longest specials first for greedy matching. */
  std::sort(specials_.begin(), specials_.end(),
            [](const auto &a, const auto &b) { return a.first.size() > b.first.size(); });

  merge_rank_.clear();
  merge_rank_.reserve(merges->arr.size());
  for (size_t r = 0; r < merges->arr.size(); ++r) {
    merge_rank_[merges->arr[r].s] = int32_t(r);
  }

  eos_id_ = int32_t(f.meta_u64("tokenizer.ggml.eos_token_id", -1));
  return true;
}

std::vector<int32_t> Tokenizer::encode_word(const std::string &word) const {
  /* raw pretoken -> alphabet symbols */
  std::vector<std::string> syms;
  syms.reserve(word.size());
  for (size_t i = 0; i < word.size(); ++i) {
    syms.push_back(byte_to_char_[uint8_t(word[i])]);
  }
  /* BPE: repeatedly merge the best-ranked adjacent pair (ties -> leftmost,
   * all occurrences merged per sweep, as in the GPT-2 reference). */
  while (syms.size() > 1) {
    int32_t best_rank = -1;
    size_t best_idx = 0;
    for (size_t i = 0; i + 1 < syms.size(); ++i) {
      auto it = merge_rank_.find(syms[i] + " " + syms[i + 1]);
      if (it == merge_rank_.end()) continue;
      if (best_rank < 0 || it->second < best_rank) {
        best_rank = it->second;
        best_idx = i;
      }
    }
    if (best_rank < 0) break;
    const std::string merged = syms[best_idx] + syms[best_idx + 1];
    std::vector<std::string> next;
    next.reserve(syms.size() - 1);
    for (size_t i = 0; i < syms.size();) {
      if (i + 1 < syms.size() && syms[i] == syms[best_idx] &&
          syms[i + 1] == syms[best_idx + 1]) {
        next.push_back(merged);
        i += 2;
      } else {
        next.push_back(syms[i]);
        i += 1;
      }
    }
    syms = std::move(next);
  }
  std::vector<int32_t> ids;
  ids.reserve(syms.size());
  for (const auto &s : syms) {
    const int32_t id = token_id(s);
    if (id >= 0) ids.push_back(id);
  }
  return ids;
}

std::vector<int32_t> Tokenizer::encode(const std::string &text) const {
  std::vector<int32_t> out;
  size_t i = 0;
  const size_t n = text.size();
  while (i < n) {
    /* special tokens: longest match at this position */
    bool matched = false;
    for (const auto &sp : specials_) {
      if (text.compare(i, sp.first.size(), sp.first) == 0) {
        out.push_back(sp.second);
        i += sp.first.size();
        matched = true;
        break;
      }
    }
    if (matched) continue;

    /* plain segment up to the next special */
    size_t j = i;
    while (j < n) {
      bool at_special = false;
      for (const auto &sp : specials_) {
        if (text.compare(j, sp.first.size(), sp.first) == 0) {
          at_special = true;
          break;
        }
      }
      if (at_special) break;
      ++j;
    }
    const std::string segment = text.substr(i, j - i);
    for (const std::string &w : pretokenize(segment)) {
      for (int32_t id : encode_word(w)) out.push_back(id);
    }
    i = j;
  }
  return out;
}

std::string Tokenizer::decode(const std::vector<int32_t> &ids) const {
  std::string out;
  for (int32_t id : ids) {
    if (id < 0 || size_t(id) >= tokens_.size()) continue;
    if (is_control(id)) continue;
    const std::string &t = tokens_[size_t(id)];
    size_t i = 0;
    while (i < t.size()) {
      const Cp c = decode_utf8(t, i);
      const std::string ch = t.substr(i, c.len);
      auto it = char_to_byte_.find(ch);
      if (it != char_to_byte_.end()) {
        out += char(it->second);
        i += c.len;
      } else {
        out += ch;
        i += c.len;
      }
    }
  }
  return out;
}

}  // namespace amg
