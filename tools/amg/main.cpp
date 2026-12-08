/*
 * amg CLI -- P0: probe / info / bench --selftest / demo-fixture.
 * `amg chat` (generation) arrives with P1.
 *
 * Copyright 2026 amg contributors
 * Licensed under the Apache License, Version 2.0 -- see LICENSE.
 */
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "amg/amg.h"
#include "amg_metallib.h"
#include "forward.hpp"
#include "gguf.hpp"
#include "gguf_writer.hpp"
#include "metal.hpp"
#include "model.hpp"
#include "model_plan.hpp"
#include "tokenizer.hpp"

static void usage() {
  std::printf(
      "amg -- Metal-native LLM inference runtime for Apple Silicon (P0)\n"
      "\n"
      "usage:\n"
      "  amg probe                                 device + Metal capability report\n"
      "  amg info <file.gguf> [max_context]        parse GGUF, dump metadata,\n"
      "                                            tensors, and the arena plan\n"
      "  amg bench --selftest                     Metal round-trip self-test\n"
      "  amg bench --decode <file.gguf> [--tokens N] [--max-ctx N]\n"
      "                                            timed batch-1 decode loop\n"
      "  amg demo-fixture <out.gguf>               write a synthetic GGUF fixture\n"
      "  amg load <file.gguf> [max_context]        full init: parse, plan,\n"
      "                                            arena, repack + verify\n"
      "  amg tokenize <file.gguf> [--json] [--pre] <text>\n"
      "                                            BPE tokenization debug\n"
      "  amg chat <file.gguf> --prompt \"...\" [--max-tokens N]\n"
      "                  [--max-ctx N] [--quiet]   greedy generation\n"
      "  amg specc <target.gguf> <draft.gguf> --prompt \"...\" [--k N]\n"
      "                  [--max-tokens N] [--max-ctx N] [--check] [--quiet]\n"
      "                                            speculative decoding (P4)\n"
      "  amg version\n");
}

static void print_value(const amg::GgufValue &v, size_t depth) {
  switch (v.kind) {
    case amg::GgufValue::UINT: std::printf("%llu", (unsigned long long)v.u); break;
    case amg::GgufValue::INT: std::printf("%lld", (long long)v.i); break;
    case amg::GgufValue::FLOAT: std::printf("%g", v.f); break;
    case amg::GgufValue::BOOL: std::printf("%s", v.b ? "true" : "false"); break;
    case amg::GgufValue::STRING:
      if (v.s.size() > 120) {
        std::printf("\"%.120s...(%zu chars)\"", v.s.c_str(), v.s.size());
      } else {
        std::printf("\"%s\"", v.s.c_str());
      }
      break;
    case amg::GgufValue::ARRAY: {
      std::printf("[");
      const size_t show = std::min<size_t>(v.arr.size(), 6);
      for (size_t i = 0; i < show; ++i) {
        if (i) std::printf(", ");
        print_value(v.arr[i], depth + 1);
      }
      if (v.arr.size() > show) std::printf(", ... +%zu more", v.arr.size() - show);
      std::printf("] (%zu)", v.arr.size());
      break;
    }
  }
}

static int cmd_probe() {
  const amg::MetalInfo i = amg::metal_probe();
  if (i.device_name.empty()) {
    std::fprintf(stderr, "amg probe: no Metal device found\n");
    return 1;
  }
  std::printf("device:                     %s\n", i.device_name.c_str());
  std::printf("gpu family:                %s\n", i.gpu_family.c_str());
  std::printf("os:                        macOS %s\n", i.os_version.c_str());
  std::printf("unified memory:            %s\n", i.unified_memory ? "yes" : "no");
  std::printf("recommended max workingset:%.1f GiB\n",
              double(i.recommended_max_working_set) / (1024.0 * 1024 * 1024));
  std::printf("max buffer length:         %.1f GiB\n",
              double(i.max_buffer_length) / (1024.0 * 1024 * 1024));
  std::printf("indirect command buffers:  %s\n", i.icb_supported ? "supported" : "unsupported");
  std::printf("Metal 4 device:            %s\n", i.metal4_device ? "yes" : "no");
  return 0;
}

static int cmd_info(const char *path, uint32_t max_ctx) {
  std::string err;
  amg::GgufFile f = amg::gguf_parse(path, &err);
  if (!f.version()) {
    std::fprintf(stderr, "amg info: %s\n", err.c_str());
    return 1;
  }

  const amg::ModelHyperparams hp = amg::extract_hyperparams(f);
  uint64_t raw = 0;
  for (const auto &t : f.tensors()) raw += t.data_size;

  std::printf("== amg info: %s ==\n", path);
  std::printf("gguf version:   %u\n", f.version());
  std::printf("alignment:      %llu\n", (unsigned long long)f.alignment());
  std::printf("architecture:   %s\n",
              hp.architecture.empty() ? "(unrecognized)" : hp.architecture.c_str());
  if (!hp.name.empty()) std::printf("name:           %s\n", hp.name.c_str());
  if (!hp.quantization.empty()) std::printf("quantization:  %s\n", hp.quantization.c_str());
  if (hp.valid) {
    std::printf(
        "model:          %u layers, hidden %u, heads %u/%u (dim %u), ffn %u, vocab %u, ctx %llu\n",
        hp.block_count, hp.embedding_length, hp.head_count, hp.head_count_kv, hp.head_dim(),
        hp.feed_forward_length, hp.vocab_size, (unsigned long long)hp.context_length);
    if (hp.expert_count) {
      std::printf("moe:            %u experts, top-%u, expert ffn %u\n", hp.expert_count,
                  hp.expert_used_count, hp.expert_feed_forward_length);
    }
    std::printf("rope:           freq_base %g, rms eps %g\n", hp.rope_freq_base, hp.rms_eps);
  }

  std::printf("\n== tensors (%llu, %llu bytes raw) ==\n", (unsigned long long)f.tensor_count(),
              (unsigned long long)raw);
  const auto &ts = f.tensors();
  const bool print_all = ts.size() <= 48 ||
      (getenv("AMG_INFO_ALL") && getenv("AMG_INFO_ALL")[0] == '1');
  auto print_tensor = [](const amg::GgufTensorInfo &t) {
    std::printf("  %-44s %-7s dims [", t.name.c_str(), amg::ggml_type_name(t.type));
    for (size_t i = 0; i < t.dims.size(); ++i) {
      std::printf("%s%llu", i ? ", " : "", (unsigned long long)t.dims[i]);
    }
    std::printf("]  %8llu bytes\n", (unsigned long long)t.data_size);
  };
  if (print_all) {
    for (const auto &t : ts) print_tensor(t);
  } else {
    auto by_size = ts;
    std::sort(by_size.begin(), by_size.end(),
              [](const amg::GgufTensorInfo &a, const amg::GgufTensorInfo &b) {
                return a.data_size > b.data_size;
              });
    for (size_t i = 0; i < 20; ++i) print_tensor(by_size[i]);
    std::printf("  ... %zu more\n", ts.size() - 20);
    /* type histogram */
    std::vector<std::pair<uint64_t, uint32_t>> hist;
    for (const auto &t : ts) {
      bool found = false;
      for (auto &h : hist) {
        if (h.second == t.type) {
          h.first++;
          found = true;
          break;
        }
      }
      if (!found) hist.push_back({1, t.type});
    }
    std::printf("  by type:");
    for (const auto &h : hist) {
      std::printf(" %s=%llu", amg::ggml_type_name(h.second), (unsigned long long)h.first);
    }
    std::printf("\n");
  }

  std::printf("\n== metadata (%zu keys) ==\n", f.metadata().size());
  for (const auto &m : f.metadata()) {
    std::printf("  %-48s = ", m.key.c_str());
    print_value(m.value, 0);
    std::printf("\n");
  }

  if (hp.valid) {
    const amg::ModelPlan plan = amg::plan_arena(hp, raw, max_ctx);
    std::printf("\n== arena plan (max context %u) ==\n", max_ctx);
    for (const auto &r : plan.regions) {
      std::printf("  %-12s offset %14llu  bytes %14llu (%.2f GiB)\n", r.name.c_str(),
                  (unsigned long long)r.offset, (unsigned long long)r.bytes,
                  double(r.bytes) / (1024.0 * 1024 * 1024));
    }
    std::printf("  %-12s %14llu\n", "total", (unsigned long long)plan.total);
  } else {
    std::printf("\n(no recognizable model architecture -- arena plan skipped)\n");
  }
  return 0;
}

static int cmd_selftest() {
  const amg::MetalInfo i = amg::metal_probe();
  std::printf("== amg bench --selftest ==\n");
  if (i.device_name.empty()) {
    std::fprintf(stderr, "no Metal device found\n");
    return 1;
  }
  std::printf("device: %s (%s), macOS %s\n", i.device_name.c_str(), i.gpu_family.c_str(),
              i.os_version.c_str());

  amg::MetalContext ctx;
  std::string err;
  if (!ctx.create(&err)) {
    std::fprintf(stderr, "amg: metal: %s\n", err.c_str());
    return 1;
  }

  /* A representative (qwen3-30b-a3b-shaped) but small plan to exercise the
   * arena layout. Real-model sizes arrive with P1 weights loading. */
  amg::ModelHyperparams hp;
  hp.valid = true;
  hp.architecture = "qwen3moe";
  hp.block_count = 48;
  hp.embedding_length = 2048;
  hp.feed_forward_length = 768;
  hp.vocab_size = 151936;
  hp.head_count = 32;
  hp.head_count_kv = 4;
  hp.key_length = 128;
  hp.value_length = 128;
  hp.expert_count = 128;
  hp.expert_used_count = 8;
  hp.expert_feed_forward_length = 768;
  hp.context_length = 40960;
  const uint64_t raw_weights = 192ull << 20; /* 192 MiB of raw tensor bytes */
  const uint32_t max_ctx = 2048;
  const amg::ModelPlan plan = amg::plan_arena(hp, raw_weights, max_ctx);

  std::vector<amg::ArenaRegionSpec> regs;
  regs.reserve(plan.regions.size());
  for (const auto &r : plan.regions) {
    regs.push_back({r.name, r.offset, r.bytes});
  }
  if (!ctx.arena_create(plan.total, &err)) {
    std::fprintf(stderr, "amg: arena: %s\n", err.c_str());
    return 1;
  }
  ctx.arena_set_regions(std::move(regs));
  std::printf("%s", ctx.arena_dump().c_str());

  /* Touch both ends of the shared mapping to confirm CPU visibility. */
  uint8_t *p = static_cast<uint8_t *>(ctx.arena_ptr());
  p[0] = 0xAB;
  p[ctx.arena_bytes() - 1] = 0xCD;
  std::printf("arena CPU visibility: ok (first 0x%02x, last 0x%02x)\n", p[0],
              p[ctx.arena_bytes() - 1]);

  if (!ctx.metallib_load(amg::embedded::metallib, amg::embedded::metallib_len, &err)) {
    std::fprintf(stderr, "amg: metallib: %s\n", err.c_str());
    return 1;
  }
  std::printf("metallib loaded (%zu bytes embedded)\n", (size_t)amg::embedded::metallib_len);

  double ms = 0;
  if (!ctx.selftest(&err, &ms)) {
    std::fprintf(stderr, "amg: selftest: %s\n", err.c_str());
    std::printf("== FAIL ==\n");
    return 1;
  }
  std::printf("kernel round-trip: PASS (submit->wait %.3f ms, 1M elements verified)\n", ms);
  std::printf("== PASS ==\n");
  return 0;
}

static std::vector<uint8_t> pattern_bytes(size_t n, uint8_t seed) {
  std::vector<uint8_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = uint8_t(i * 7 + seed);
  return v;
}

static int cmd_fixture(const char *out_path) {
  amg::GgufWriter w;
  w.kv_string("general.architecture", "qwen3moe");
  w.kv_string("general.name", "amg-fixture");
  w.kv_string("general.quantization", "Q4_K_M");
  w.kv_u32("general.file_type", 15);
  w.kv_u32("qwen3moe.block_count", 48);
  w.kv_u64("qwen3moe.context_length", 40960);
  w.kv_u32("qwen3moe.embedding_length", 2048);
  w.kv_u32("qwen3moe.feed_forward_length", 768);
  w.kv_u32("qwen3moe.vocab_size", 151936);
  w.kv_u32("qwen3moe.expert_count", 128);
  w.kv_u32("qwen3moe.expert_used_count", 8);
  w.kv_u32("qwen3moe.expert_feed_forward_length", 768);
  w.kv_u32("qwen3moe.attention.head_count", 32);
  w.kv_u32("qwen3moe.attention.head_count_kv", 4);
  w.kv_u32("qwen3moe.attention.key_length", 128);
  w.kv_u32("qwen3moe.attention.value_length", 128);
  w.kv_f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
  w.kv_u32("qwen3moe.rope.freq_base", 1000000);
  w.kv_array_string("tokenizer.ggml.tokens", {"<pad>", "hello", "world", "!"});

  /* token_embd: F32 [64,32]; Q8_0 [32,4] (4 blocks x 34B);
   * Q4_K [256,2] (2 superblocks x 144B); Q6_K [256] (1 superblock x 210B). */
  w.tensor("token_embd.weight", 0, {64, 32}, pattern_bytes(64 * 32 * 4, 1));
  w.tensor("blk.0.attn_q.weight", 8, {32, 4}, pattern_bytes(4 * 34, 2));
  w.tensor("blk.0.ffn_gate_exps.weight", 12, {256, 2}, pattern_bytes(2 * 144, 3));
  w.tensor("output.weight", 14, {256}, pattern_bytes(210, 4));

  const std::vector<uint8_t> bytes = w.finalize();
  std::ofstream f(out_path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "amg: cannot write '%s'\n", out_path);
    return 1;
  }
  f.write(reinterpret_cast<const char *>(bytes.data()), (std::streamsize)bytes.size());
  f.close();
  std::printf("wrote %s (%zu bytes, 4 tensors, qwen3moe-shaped metadata)\n", out_path,
              bytes.size());
  return 0;
}

static int cmd_load(const char *path, uint32_t max_ctx) {
  amg_config cfg{};
  cfg.model_path = path;
  cfg.max_context_tokens = max_ctx;
  amg_status st = AMG_OK;
  amg_model *m = amg_init(&cfg, &st);
  if (!m) {
    std::fprintf(stderr, "amg load: %s\n", amg_status_string(st));
    return 1;
  }
  amg_model_info info;
  if (amg_model_get_info(m, &info) != AMG_OK) {
    std::fprintf(stderr, "amg load: introspection failed\n");
    amg_free(m);
    return 1;
  }
  std::printf("loaded: %s [%s / %s]\n", info.name, info.architecture,
              info.quantization);
  std::printf("  %u layers, heads %u/%u (dim %u), vocab %u, ffn %u",
              info.n_layers, info.n_heads, info.n_kv_heads, info.head_dim,
              info.vocab_size, info.feed_forward_length);
  if (info.expert_count) {
    std::printf(", %u experts top-%u (ffn %u)", info.expert_count,
                info.expert_used, info.expert_ffn_length);
  }
  std::printf("\n  %llu tensors, arena %.2f GiB (allocated + repacked + verified)\n",
              (unsigned long long)info.n_tensors,
              double(info.arena_bytes) / (1024.0 * 1024 * 1024));
  for (uint32_t i = 0; i < info.n_regions; ++i) {
    std::printf("  %-12s offset %14llu  bytes %14llu\n", info.regions[i].name,
                (unsigned long long)info.regions[i].offset,
                (unsigned long long)info.regions[i].bytes);
  }
  amg_free(m);
  return 0;
}

static int cmd_tokenize(const char *path, bool json_out, bool show_pre,
                        const char *text) {
  std::string err;
  amg::GgufFile f = amg::gguf_parse(path, &err);
  if (!f.version()) {
    std::fprintf(stderr, "amg tokenize: %s\n", err.c_str());
    return 1;
  }
  amg::Tokenizer tok;
  if (!tok.build(f, &err)) {
    std::fprintf(stderr, "amg tokenize: %s\n", err.c_str());
    return 1;
  }
  const std::vector<int32_t> ids = tok.encode(text);
  if (json_out) {
    std::printf("{\"ids\":[");
    for (size_t i = 0; i < ids.size(); ++i) {
      std::printf("%s%d", i ? "," : "", ids[i]);
    }
    std::printf("]}\n");
    return 0;
  }
  std::printf("tokenizer: %u tokens, eos %d\n", tok.vocab_size(), tok.eos_id());
  std::printf("text: %s\n", text);
  if (show_pre) {
    std::printf("pretokens:");
    for (const auto &w : amg::Tokenizer::pretokenize(text)) {
      std::printf(" [%s]", w.c_str());
    }
    std::printf("\n");
  }
  std::printf("ids (%zu):", ids.size());
  for (int32_t id : ids) std::printf(" %d", id);
  std::printf("\npieces:");
  for (int32_t id : ids) std::printf(" {%s}", tok.token_text(id).c_str());
  std::printf("\nroundtrip: %s\n",
              tok.decode(ids) == std::string(text) ? "ok" : "MISMATCH");
  return 0;
}

static int cmd_chat(const char *path, const char *prompt, uint32_t max_tokens,
                    uint32_t max_ctx, bool quiet) {
  /* Tokenizer is CLI-owned (the engine speaks token ids). */
  std::string err;
  amg::GgufFile f = amg::gguf_parse(path, &err);
  if (!f.version()) {
    std::fprintf(stderr, "amg chat: %s\n", err.c_str());
    return 1;
  }
  amg::Tokenizer tok;
  if (!tok.build(f, &err)) {
    std::fprintf(stderr, "amg chat: %s\n", err.c_str());
    return 1;
  }

  amg_config cfg{};
  cfg.model_path = path;
  cfg.max_context_tokens = max_ctx;
  amg_status st = AMG_OK;
  amg_model *m = amg_init(&cfg, &st);
  if (!m) {
    std::fprintf(stderr, "amg chat: %s\n", amg_status_string(st));
    return 1;
  }

  /* Qwen3 chat template + encode */
  const std::string text =
      std::string("<|im_start|>user\n") + prompt +
      "<|im_end|>\n<|im_start|>assistant\n";
  std::vector<int32_t> ids = tok.encode(text);
  if (!quiet) {
    std::fprintf(stderr, "prompt: %zu tokens\n", ids.size());
  }

  /* Prefill */
  amg_result res{};
  {
    amg_step step{AMG_STEP_PREFILL, ids.data(), uint32_t(ids.size()), 0};
    if (amg_execute(m, &step) != AMG_OK ||
        amg_synchronize(m, &res) != AMG_OK) {
      std::fprintf(stderr, "amg chat: prefill failed\n");
      amg_free(m);
      return 1;
    }
  }

  const uint32_t vocab = tok.vocab_size();
  auto argmax = [&](const float *lg) -> int32_t {
    int32_t best = 0;
    float bv = lg[0];
    for (uint32_t i = 1; i < vocab; ++i) {
      if (lg[i] > bv) {
        bv = lg[i];
        best = int32_t(i);
      }
    }
    return best;
  };

  const int32_t eos = tok.eos_id();
  int32_t next = argmax(res.logits);
  uint32_t pos = uint32_t(ids.size());
  uint32_t generated = 0;

  const auto t0 = std::chrono::steady_clock::now();
  std::string out_text;
  while (generated < max_tokens && next != eos) {
    out_text += tok.decode({next});
    if (!quiet) {
      std::printf("%s", tok.decode({next}).c_str());
      std::fflush(stdout);
    }
    ++generated;
    amg_step step{AMG_STEP_DECODE, &next, 1, pos};
    if (amg_execute(m, &step) != AMG_OK || amg_synchronize(m, &res) != AMG_OK) {
      std::fprintf(stderr, "amg chat: decode failed at pos %u\n", pos);
      amg_free(m);
      return 1;
    }
    ++pos;
    next = argmax(res.logits);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double secs = std::chrono::duration<double>(t1 - t0).count();

  if (quiet) {
    std::printf("%s\n", out_text.c_str());
  } else {
    std::printf("\n");
    std::fprintf(stderr, "\n[generated %u tokens in %.2fs -> %.1f tok/s]\n",
                 generated, secs, generated > 0 ? generated / secs : 0.0);
  }
  amg_free(m);
  return 0;
}

/* ---- P4: speculative decoding driver ------------------------------------
 *
 * A small draft model proposes K greedy tokens per round; the target
 * verifies them in ONE batched pass over [last, d1..dK] (M = K+1). Verify
 * row m is the target's distribution for position n+m, so greedy
 * acceptance is: take the longest prefix of drafts matching the target's
 * argmax chain, then commit the correction/bonus token. Every round
 * commits at least one token (the correction), so the target never runs
 * a separate decode step.
 *
 * KV rollback is a position-counter reset: rejected slots are overwritten
 * by the next round's writes (both models re-write their anchor position).
 *
 * `--check` re-runs plain greedy decode on the same prompt and requires
 * the token streams to match EXACTLY (greedy spec == greedy plain).
 */
static int cmd_specc(const char *target_path, const char *draft_path,
                     const char *prompt, uint32_t max_tokens, uint32_t k,
                     bool check, bool quiet, uint32_t max_ctx) {
  if (k == 0 || k + 1 > 8) {
    std::fprintf(stderr, "amg specc: --k must be 1..7 (verify batch = k+1 <= 8)\n");
    return 2;
  }
  std::string err;
  amg::GgufFile f = amg::gguf_parse(target_path, &err);
  if (!f.version()) {
    std::fprintf(stderr, "amg specc: %s\n", err.c_str());
    return 1;
  }
  amg::Tokenizer tok;
  if (!tok.build(f, &err)) {
    std::fprintf(stderr, "amg specc: %s\n", err.c_str());
    return 1;
  }

  amg_config tcfg{}, dcfg{};
  tcfg.model_path = target_path;
  tcfg.max_context_tokens = max_ctx;
  dcfg.model_path = draft_path;
  dcfg.max_context_tokens = max_ctx;
  amg_status st = AMG_OK;
  amg_model *tm = amg_init(&tcfg, &st);
  if (!tm) {
    std::fprintf(stderr, "amg specc: target: %s\n", amg_status_string(st));
    return 1;
  }
  amg_model *dm = amg_init(&dcfg, &st);
  if (!dm) {
    std::fprintf(stderr, "amg specc: draft: %s\n", amg_status_string(st));
    amg_free(tm);
    return 1;
  }
  amg_model_info tinfo{};
  amg_model_get_info(tm, &tinfo);
  amg_model_info dinfo{};
  amg_model_get_info(dm, &dinfo);
  if (dinfo.vocab_size != tok.vocab_size()) {
    std::fprintf(stderr,
                  "amg specc: draft vocab (%u) != target tokenizer vocab (%u)\n",
                  dinfo.vocab_size, tok.vocab_size());
    amg_free(dm);
    amg_free(tm);
    return 1;
  }

  const std::string text =
      std::string("<|im_start|>user\n") + prompt +
      "<|im_end|>\n<|im_start|>assistant\n";
  std::vector<int32_t> ids = tok.encode(text);
  if (!quiet) {
    std::fprintf(stderr,
                 "amg specc: prompt %zu tokens, K=%u, target %u layers / "
                 "draft %u layers\n",
                 ids.size(), k, tinfo.n_layers, dinfo.n_layers);
  }

  const uint32_t vocab = tok.vocab_size();
  auto argmax = [&](const float *lg) -> int32_t {
    int32_t best = 0;
    float bv = lg[0];
    for (uint32_t i = 1; i < vocab; ++i) {
      if (lg[i] > bv) {
        bv = lg[i];
        best = int32_t(i);
      }
    }
    return best;
  };
  const int32_t eos = tok.eos_id();

  auto prefill = [&](amg_model *m, amg_result *r) -> bool {
    amg_step step{AMG_STEP_PREFILL, ids.data(), uint32_t(ids.size()), 0};
    return amg_execute(m, &step) == AMG_OK && amg_synchronize(m, r) == AMG_OK;
  };
  amg_result tres{}, dres{};
  if (!prefill(tm, &tres) || !prefill(dm, &dres)) {
    std::fprintf(stderr, "amg specc: prefill failed\n");
    amg_free(dm);
    amg_free(tm);
    return 1;
  }

  /* Loop state: n committed tokens (positions 0..n-1), last = token at
   * position n-1. Both KV caches are valid through position n-1. */
  uint32_t n = uint32_t(ids.size());
  int32_t last = ids.back();

  std::vector<int32_t> emitted;
  uint32_t rounds = 0, accepted_total = 0;
  double draft_secs = 0.0, verify_secs = 0.0;
  double draft_gpu_secs = 0.0, verify_gpu_secs = 0.0;
  bool hit_eos = false;

  const auto t0 = std::chrono::steady_clock::now();
  while (emitted.size() < max_tokens && !hit_eos) {
    /* 1. Draft chain: K greedy proposals. The draft processes
     *    [last, d1..d_{K-1}] at positions [n-1 .. n+K-2] (K steps) --
     *    re-processing `last` at n-1 is an identical KV rewrite. */
    std::vector<int32_t> props;
    props.reserve(k);
    {
      const auto d0 = std::chrono::steady_clock::now();
      int32_t anchor = last;
      uint32_t dpos = n - 1;
      for (uint32_t i = 0; i < k; ++i) {
        amg_step stp{AMG_STEP_DECODE, &anchor, 1, dpos};
        if (amg_execute(dm, &stp) != AMG_OK ||
            amg_synchronize(dm, &dres) != AMG_OK) {
          std::fprintf(stderr, "amg specc: draft step failed at pos %u\n", dpos);
          amg_free(dm);
          amg_free(tm);
          return 1;
        }
        double dg = 0.0;
        amg_last_gpu_seconds(dm, &dg);
        draft_gpu_secs += dg;
        anchor = argmax(dres.logits);
        props.push_back(anchor);
        ++dpos;
      }
      draft_secs +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - d0)
              .count();
    }

    /* 2. Verify: target checks [last, d1..dK] at [n-1 .. n+K-1]. */
    std::vector<int32_t> batch;
    batch.reserve(k + 1);
    batch.push_back(last);
    batch.insert(batch.end(), props.begin(), props.end());
    {
      const auto v0 = std::chrono::steady_clock::now();
      double gpu_t = 0.0;
      amg_step stp{AMG_STEP_SPEC_VERIFY, batch.data(), k + 1, n - 1};
      if (amg_execute(tm, &stp) != AMG_OK ||
          amg_synchronize(tm, &tres) != AMG_OK) {
        std::fprintf(stderr, "amg specc: verify failed at pos %u\n", n - 1);
        amg_free(dm);
        amg_free(tm);
        return 1;
      }
      amg_last_gpu_seconds(tm, &gpu_t);
      verify_secs +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - v0)
              .count();
      verify_gpu_secs += gpu_t;
    }

    /* 3. Greedy prefix acceptance: row m is the target's dist for
     *    position n+m; d_{j+1} (props[j]) is accepted iff it equals
     *    argmax(row j). All match -> j = K, bonus = argmax(row K). */
    std::vector<int32_t> tgt(k + 1);
    for (uint32_t m = 0; m <= k; ++m) {
      tgt[m] = argmax(tres.logits + uint64_t(m) * vocab);
    }
    uint32_t j = 0;
    while (j < k && props[j] == tgt[j]) ++j;

    /* 4. Commit d1..dj then the correction/bonus tgt[j]. */
    for (uint32_t i = 0; i < j && !hit_eos; ++i) {
      emitted.push_back(props[i]);
      if (props[i] == eos) hit_eos = true;
    }
    if (!hit_eos) {
      emitted.push_back(tgt[j]);
      if (tgt[j] == eos) hit_eos = true;
    }
    accepted_total += j;
    last = tgt[j];
    n += j + 1;
    ++rounds;
    if (emitted.size() > max_tokens) emitted.resize(max_tokens);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double secs = std::chrono::duration<double>(t1 - t0).count();

  const std::string out_text = tok.decode(emitted);
  std::printf("%s\n", out_text.c_str());
  std::fprintf(stderr,
               "\n[specc: %zu tokens in %.2fs -> %.1f tok/s | rounds=%u "
               "accepted/round=%.2f draft=%.0f%% verify=%.0f%%]\n"
               "[  draft: %.2f s wall (%.1f ms/step gpu) | verify: %.2f s "
               "wall (%.1f ms/round gpu)]\n",
               emitted.size(), secs,
               emitted.size() > 0 ? emitted.size() / secs : 0.0,
               rounds, rounds > 0 ? double(accepted_total) / rounds : 0.0,
               secs > 0 ? 100.0 * draft_secs / secs : 0.0,
               secs > 0 ? 100.0 * verify_secs / secs : 0.0,
               draft_secs,
               rounds > 0 && k > 0
                   ? 1e3 * draft_gpu_secs / (rounds * k) : 0.0,
               verify_secs,
               rounds > 0 ? 1e3 * verify_gpu_secs / rounds : 0.0);

  /* --check: plain greedy decode on the same target must produce the exact
   * same token stream (greedy spec == greedy plain by construction). */
  int rc = 0;
  if (check && !emitted.empty()) {
    if (!prefill(tm, &tres)) {
      std::fprintf(stderr, "amg specc: check prefill failed\n");
      rc = 1;
    } else {
      std::vector<int32_t> plain;
      int32_t next = argmax(tres.logits);
      uint32_t pos = uint32_t(ids.size());
      while (plain.size() < emitted.size()) {
        plain.push_back(next);
        if (next == eos) break;
        amg_step stp{AMG_STEP_DECODE, &next, 1, pos};
        if (amg_execute(tm, &stp) != AMG_OK ||
            amg_synchronize(tm, &tres) != AMG_OK) {
          std::fprintf(stderr, "amg specc: check decode failed at pos %u\n", pos);
          rc = 1;
          break;
        }
        ++pos;
        next = argmax(tres.logits);
      }
      if (rc == 0) {
        size_t i = 0;
        while (i < plain.size() && i < emitted.size() && plain[i] == emitted[i]) ++i;
        if (i == emitted.size() && plain.size() == emitted.size()) {
          std::fprintf(stderr, "[check: %zu tokens MATCH plain greedy]\n", i);
        } else {
          std::fprintf(stderr,
                       "[check: DIFF at token %zu: spec=%d '%s' vs plain=%d '%s']\n",
                       i, i < emitted.size() ? emitted[i] : -1,
                       i < emitted.size() ? tok.token_text(emitted[i]).c_str() : "",
                       i < plain.size() ? plain[i] : -1,
                       i < plain.size() ? tok.token_text(plain[i]).c_str() : "");
          rc = 1;
        }
      }
    }
  }

  amg_free(dm);
  amg_free(tm);
  return rc;
}

static int cmd_fwdcmp(const char *path, const char *ptext, uint32_t gen_tokens) {
  /* gen mode: CPU greedy generation (for semantic experiments) */
  std::string err;
  amg::GgufFile f = amg::gguf_parse(path, &err);
  if (!f.version()) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  amg::ModelHyperparams hp = amg::extract_hyperparams(f);
  amg::ModelGraph g;
  if (!g.build(f, hp, &err)) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  amg::Tokenizer tok;
  if (!tok.build(f, &err)) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  const uint32_t max_ctx = 512;
  amg::ModelPlan plan = amg::plan_arena(hp, g.weights_bytes(), max_ctx);
  amg::MetalContext ctx;
  if (!ctx.create(&err) || !ctx.arena_create(plan.total, &err)) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  uint8_t *arena = static_cast<uint8_t *>(ctx.arena_ptr());
  if (g.repack(arena + plan.regions[0].offset, &err) == 0) return 1;
  amg::ForwardLayout L;
  if (!L.build(hp, plan, max_ctx)) return 1;

  const std::string text =
      std::string("<|im_start|>user\n") + ptext + "<|im_end|>\n<|im_start|>assistant\n";
  std::vector<int32_t> ids = tok.encode(text);
  for (uint32_t p = 0; p < ids.size(); ++p) {
    if (!amg::forward_cpu(g, hp, arena, L, uint32_t(ids[p]), p, &err, nullptr)) {
      std::fprintf(stderr, "amg fwdcmp: cpu: %s\n", err.c_str());
      return 1;
    }
  }
  const uint32_t vocab = hp.vocab_size;
  int32_t next = amg::greedy_argmax(arena, L, vocab);
  if (getenv("AMG_DUMP_TOPK")) {
    const float *lg =
        reinterpret_cast<const float *>(arena + L.act_base + L.logits);
    std::vector<std::pair<float, int32_t>> all;
    for (uint32_t i = 0; i < vocab; ++i) all.push_back({lg[i], int32_t(i)});
    std::partial_sort(all.begin(), all.begin() + 20, all.end(),
                      [](auto &a, auto &b) { return a.first > b.first; });
    for (int i = 0; i < 20; ++i) {
      std::fprintf(stderr, "top%-3d id=%-7d logit=%-12.6f [%s]\n", i + 1,
                   all[i].second, double(all[i].first),
                   tok.token_text(all[i].second).c_str());
    }
  }
  uint32_t pos = uint32_t(ids.size());
  std::string out;
  for (uint32_t n = 0; n < gen_tokens && next != tok.eos_id(); ++n) {
    out += tok.decode({next});
    if (!amg::forward_cpu(g, hp, arena, L, uint32_t(next), pos, &err, nullptr)) {
      std::fprintf(stderr, "amg fwdcmp: cpu: %s\n", err.c_str());
      return 1;
    }
    ++pos;
    next = amg::greedy_argmax(arena, L, vocab);
    if (getenv("AMG_DUMP_TOPK")) {
      const float *lg =
          reinterpret_cast<const float *>(arena + L.act_base + L.logits);
      std::vector<std::pair<float, int32_t>> all;
      for (uint32_t i = 0; i < vocab; ++i) all.push_back({lg[i], int32_t(i)});
      std::partial_sort(all.begin(), all.begin() + 3, all.end(),
                        [](auto &a, auto &b) { return a.first > b.first; });
      std::fprintf(stderr,
                   "pos %u: top1=%d[%s] %.6f  top2=%d[%s] %.6f  gap=%.6f\n", pos,
                   all[0].second, tok.token_text(all[0].second).c_str(),
                   double(all[0].first), all[1].second,
                   tok.token_text(all[1].second).c_str(), double(all[1].first),
                   double(all[0].first - all[1].first));
    }
  }
  std::printf("%s\n", out.c_str());
  return 0;
}

static int cmd_fwdcmp_batch(const char *path, const char *ptext) {
  std::string err;
  amg::GgufFile f = amg::gguf_parse(path, &err);
  if (!f.version()) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  amg::ModelHyperparams hp = amg::extract_hyperparams(f);
  amg::ModelGraph g;
  if (!g.build(f, hp, &err)) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  amg::Tokenizer tok;
  if (!tok.build(f, &err)) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  const uint32_t max_ctx = 512;
  amg::ModelPlan plan = amg::plan_arena(hp, g.weights_bytes(), max_ctx);
  amg::MetalContext ctx;
  if (!ctx.create(&err)) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  const char *kernels[] = {
      "amg_rmsnorm_multi_f32", "amg_rope_neox_f32", "amg_attn_gqa_simple_f32", "amg_attn_flash_f32", "amg_gemv_qkv", "amg_gemv_q4_k_acc", "amg_qknorm_rope_f32", "amg_gemv_q4_k_pre", "amg_gemv_q4_k_acc_pre", "amg_gemv_qkv_pre", "amg_gemm_q4_k_m_pre", "amg_moe_gateup_q4k_pre", "amg_moe_down_q4k_pre", "amg_moe_down_q6k_pre", "amg_gemv_q6_k_pre", "amg_gemm_q6_k_m_pre",
      "amg_add_f32",           "amg_swiglu_f32",    "amg_kv_write_f32",
      "amg_gemv_q8_0",         "amg_gemv_q4_k",     "amg_gemv_q6_k", "amg_gemv_f16",
      "amg_gemv_f32", "amg_moe_topk_f32", "amg_moe_gateup_q4k", "amg_moe_down_q6k", "amg_moe_down_q4k", "amg_moe_combine",
      "amg_gemm_q8_0_m",       "amg_gemm_q4_k_m",   "amg_gemm_q6_k_m",
      "amg_attn_scores_m",     "amg_attn_softmax_m", "amg_attn_av_m",
      "amg_rope_m_f32",        "amg_kv_write_m_f32", "amg_gemv_f16", "amg_gemm_f16_m",
      "amg_dequant_q8_0",      "amg_dequant_q4_k",  "amg_dequant_q6_k",
  };
  if (!ctx.metallib_load(amg::embedded::metallib, amg::embedded::metallib_len,
                        &err)) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  for (const char *k : kernels) {
    if (!ctx.kernel_load(k, &err)) {
      std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
      return 1;
    }
  }
  if (!ctx.arena_create(plan.total, &err)) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  std::vector<amg::ArenaRegionSpec> regs;
  for (const auto &r : plan.regions) regs.push_back({r.name, r.offset, r.bytes});
  ctx.arena_set_regions(std::move(regs));
  uint8_t *arena = static_cast<uint8_t *>(ctx.arena_ptr());
  if (g.repack(arena + plan.regions[0].offset, &err) == 0) return 1;
  amg::ForwardLayout L;
  if (!L.build(hp, plan, max_ctx)) return 1;

  const std::string text =
      std::string("<|im_start|>user\n") + ptext + "<|im_end|>\n<|im_start|>assistant\n";
  std::vector<int32_t> ids = tok.encode(text);
  const uint32_t start = 0; /* batch over the first M prompt tokens */
  const uint32_t M = getenv("AMG_BATCH_M") ? uint32_t(atoi(getenv("AMG_BATCH_M"))) : 5;
  if (M > ids.size()) {
    std::fprintf(stderr, "amg fwdcmp: prompt too short for M=%u\n", M);
    return 1;
  }

  /* CPU mirror ground truth: positions 0..M-1, capturing logits each. */
  std::vector<std::vector<float>> cpu_logits;
  for (uint32_t p = 0; p < M; ++p) {
    if (!amg::forward_cpu(g, hp, arena, L, uint32_t(ids[p]), p, &err, nullptr)) {
      std::fprintf(stderr, "amg fwdcmp: cpu: %s\n", err.c_str());
      return 1;
    }
    const float *lg = reinterpret_cast<const float *>(arena + L.act_base + L.logits);
    cpu_logits.emplace_back(lg, lg + hp.vocab_size);
  }

  /* GPU batch pass over the same tokens at the same positions. */
  std::vector<int32_t> batch(ids.begin(), ids.begin() + M);

  /* GPU batch verify pass over the same tokens. */
  const auto t0 = std::chrono::steady_clock::now();
  double gpu_secs = 0.0;
  if (!amg::forward_batch(g, hp, ctx, arena, ctx.arena_buffer_id(), L,
                          batch.data(), M, start, &err, &gpu_secs)) {
    std::fprintf(stderr, "amg fwdcmp: batch: %s\n", err.c_str());
    return 1;
  }
  const auto t1 = std::chrono::steady_clock::now();
  /* second run (warm): isolates first-GPU-touch page-fault costs */
  double gpu_secs2 = 0.0;
  {
    const auto t2 = std::chrono::steady_clock::now();
    if (!amg::forward_batch(g, hp, ctx, arena, ctx.arena_buffer_id(), L,
                            batch.data(), M, start, &err, &gpu_secs2)) {
      std::fprintf(stderr, "amg fwdcmp: batch2: %s\n", err.c_str());
      return 1;
    }
    const auto t3 = std::chrono::steady_clock::now();
    std::printf("batch pass 2: %u tokens, %.1f ms wall (%.1f ms GPU)\n", M,
                std::chrono::duration<double, std::milli>(t3 - t2).count(),
                gpu_secs2 * 1e3);
  }

  int fails = 0;
  for (uint32_t m = 0; m < M; ++m) {
    const float *gl = reinterpret_cast<const float *>(
        arena + L.act_base + L.blogits + uint64_t(m) * hp.vocab_size * 4);
    double worst = 0.0;
    int32_t g_best = 0, c_best = 0;
    float gb = gl[0], cb = cpu_logits[start + m][0];
    for (uint32_t i = 1; i < hp.vocab_size; ++i) {
      if (gl[i] > gb) { gb = gl[i]; g_best = int32_t(i); }
      if (cpu_logits[start + m][i] > cb) { cb = cpu_logits[start + m][i]; c_best = int32_t(i); }
    }
    for (uint32_t i = 0; i < hp.vocab_size; ++i) {
      const double denom = std::max(1.0, std::fabs(double(cpu_logits[start + m][i])));
      const double e = std::fabs(double(gl[i]) - double(cpu_logits[start + m][i])) / denom;
      if (e > worst) worst = e;
    }
    const bool ok = worst <= 1e-3 && g_best == c_best;
    std::printf("pos %u: logits worst rel err %.3g, argmax %s (%d vs %d)%s\n",
                start + m, worst, g_best == c_best ? "match" : "MISMATCH",
                g_best, c_best, ok ? "" : "  <-- DIVERGENT");
    if (!ok) ++fails;
  }
  std::printf("batch pass: %u tokens, %.1f ms wall (%.1f ms GPU)\n", M,
              std::chrono::duration<double, std::milli>(t1 - t0).count(),
              gpu_secs * 1e3);
  if (fails) {
    std::printf("%d/%u positions divergent\n", fails, M);
    return 1;
  }
  std::printf("batch verify matches CPU mirror\n");
  return 0;
}

static int cmd_fwdcmp_full(const char *path, const char *ptext) {
  std::string err;
  amg::GgufFile f = amg::gguf_parse(path, &err);
  if (!f.version()) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  amg::ModelHyperparams hp = amg::extract_hyperparams(f);
  amg::ModelGraph g;
  if (!g.build(f, hp, &err)) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  amg::Tokenizer tok;
  if (!tok.build(f, &err)) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  const uint32_t max_ctx = 256;
  amg::ModelPlan plan = amg::plan_arena(hp, g.weights_bytes(), max_ctx);
  amg::MetalContext ctx;
  if (!ctx.create(&err)) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  /* Init-order A/B (process-context zero-write arc, §14): the passing
   * test_metal probe creates the arena BEFORE loading the metallib and
   * pipelines; this command loaded first. AMG_ARENA_FIRST=1 mirrors the
   * probe order. */
  static const bool arena_first = [] {
    const char *e = getenv("AMG_ARENA_FIRST");
    return e && e[0] == '1';
  }();
  if (arena_first &&
      !ctx.arena_create(plan.total, &err)) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  if (!ctx.metallib_load(amg::embedded::metallib,
                                              amg::embedded::metallib_len, &err)) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  const char *kernels[] = {
      "amg_rmsnorm_multi_f32", "amg_rope_neox_f32", "amg_attn_gqa_simple_f32", "amg_attn_flash_f32", "amg_gemv_qkv", "amg_gemv_q4_k_acc", "amg_qknorm_rope_f32", "amg_gemv_q4_k_pre", "amg_gemv_q4_k_acc_pre", "amg_gemv_qkv_pre", "amg_gemm_q4_k_m_pre", "amg_moe_gateup_q4k_pre", "amg_moe_down_q4k_pre", "amg_moe_down_q6k_pre", "amg_gemv_q6_k_pre", "amg_gemm_q6_k_m_pre",
      "amg_add_f32",           "amg_swiglu_f32",    "amg_kv_write_f32",
      "amg_attn_scores_f32",    "amg_attn_softmax_f32", "amg_attn_av_f32",
      "amg_gemv_q8_0",         "amg_gemv_q4_k",     "amg_gemv_q6_k", "amg_gemv_f16",
      "amg_gemv_f32", "amg_moe_topk_f32", "amg_moe_gateup_q4k", "amg_moe_down_q6k", "amg_moe_down_q4k", "amg_moe_combine",
      "amg_dequant_q8_0",      "amg_dequant_q4_k",  "amg_dequant_q6_k",
  };
  for (const char *k : kernels) {
    if (!ctx.kernel_load(k, &err)) {
      std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
      return 1;
    }
  }
  if (!arena_first && !ctx.arena_create(plan.total, &err)) {
    std::fprintf(stderr, "amg fwdcmp: %s\n", err.c_str());
    return 1;
  }
  std::vector<amg::ArenaRegionSpec> regs;
  for (const auto &r : plan.regions) regs.push_back({r.name, r.offset, r.bytes});
  ctx.arena_set_regions(std::move(regs));
  uint8_t *arena = static_cast<uint8_t *>(ctx.arena_ptr());
  {
    std::string err2;
    uint8_t *via = static_cast<uint8_t *>(ctx.buffer_contents(
        ctx.arena_buffer_id()));
    std::printf(" arena-probe: ptr=%p via-binding=%p total=%llu\n"
                "  regions: W@0=%llu A@2=%llu kv@1=%llu\n",
                (void *)arena, (void *)via,
                (unsigned long long)plan.total,
                (unsigned long long)plan.regions[0].offset,
                (unsigned long long)plan.regions[2].offset,
                (unsigned long long)plan.regions[1].offset);
    (void)err2;
  }
  /* Process-context probe (§14 arc): run the EXACT d0 rmsnorm dispatch
   * right here, before repack and any forward work. If it writes, the
   * zero-write appears only after later app steps -- bisect forward;
   * if it zeroes, the divergence is in init steps before this point. */
  if (getenv("AMG_EARLY_BATCH")) {
    amg::KernelDispatch d;
    d.name = "amg_rmsnorm_multi_f32";
    d.buffers = {ctx.arena_buffer_id(), ctx.arena_buffer_id(),
                 ctx.arena_buffer_id()};
    /* L.x = act slot 0, L.h = act slot 1 (hidden=2560 floats): the
     * exact offsets the real d0 push binds. Fill x + predict h
     * CPU-side so a zero-write is distinguishable from rmsnorm(0). */
    std::vector<float> xin(2560);
    for (uint32_t i = 0; i < 2560; ++i)
      xin[i] = -0.5f + float(i % 13) / 13.0f;
    std::memcpy(arena + plan.regions[2].offset, xin.data(), 2560 * 4);
    double ss = 0.0;
    for (uint32_t i = 0; i < 2560; ++i) ss += double(xin[i]) * double(xin[i]);
    const float inv = float(1.0 / std::sqrt(ss / 2560.0 + 1e-6));
    /* w read from arena at attn_norm offset (repacked by now? no --
     * this runs BEFORE repack, so fill w too) */
    std::vector<float> wv(2560);
    for (uint32_t i = 0; i < 2560; ++i)
      wv[i] = 0.5f + float(i % 7) / 7.0f;
    std::memcpy(arena + 388966400ull, wv.data(), 2560 * 4);
    d.offsets = {plan.regions[2].offset,
                 388966400ull,
                 plan.regions[2].offset + 10240};
    d.args = {{0x00, 0x0a, 0x00, 0x00}, {0x01, 0x00, 0x00, 0x00},
              {0xbd, 0x37, 0x86, 0x35}, {0x00, 0x0a, 0x00, 0x00}};
    d.grid = 128;
    d.group = 128;
    double g0 = 0.0;
    if (!ctx.kernel_run_batch({d}, &err, &g0)) {
      std::fprintf(stderr, "amg early-batch: %s\n", err.c_str());
      return 1;
    }
    const float *h = reinterpret_cast<const float *>(
        arena + plan.regions[2].offset + 10240);
    const float expect0 = xin[0] * inv * wv[0];
    const float expect1 = xin[1] * inv * wv[1];
    std::fprintf(stderr,
                 "amg early-batch: ran, gpu=%.3fms  h[0..3]=%g %g %g %g "
                 "(expect[0..1]=%g %g)\n",
                 g0 * 1e3, double(h[0]), double(h[1]), double(h[2]),
                 double(h[3]), double(expect0), double(expect1));
  }
  if (g.repack(arena + plan.regions[0].offset, &err) == 0) {
    std::fprintf(stderr, "amg fwdcmp: repack failed\n");
    return 1;
  }
  amg::ForwardLayout L;
  if (!L.build(hp, plan, max_ctx)) {
    std::fprintf(stderr, "amg fwdcmp: layout failed\n");
    return 1;
  }
  if (getenv("AMG_EARLY_BATCH2")) {
    /* post-repack variant: same fill+dispatch after g.repack ran. If
     * this zeroes while the pre-repack probe wrote, repack is the
     * poisoning step. */
    amg::KernelDispatch d;
    d.name = "amg_rmsnorm_multi_f32";
    d.buffers = {ctx.arena_buffer_id(), ctx.arena_buffer_id(),
                 ctx.arena_buffer_id()};
    std::vector<float> xin(2560);
    for (uint32_t i = 0; i < 2560; ++i)
      xin[i] = -0.5f + float(i % 13) / 13.0f;
    std::memcpy(arena + plan.regions[2].offset, xin.data(), 2560 * 4);
    double ss = 0.0;
    for (uint32_t i = 0; i < 2560; ++i) ss += double(xin[i]) * double(xin[i]);
    const float inv = float(1.0 / std::sqrt(ss / 2560.0 + 1e-6));
    std::vector<float> wv(2560);
    for (uint32_t i = 0; i < 2560; ++i)
      wv[i] = 0.5f + float(i % 7) / 7.0f;
    std::memcpy(arena + 388966400ull, wv.data(), 2560 * 4);
    d.offsets = {plan.regions[2].offset,
                 388966400ull,
                 plan.regions[2].offset + 10240};
    d.args = {{0x00, 0x0a, 0x00, 0x00}, {0x01, 0x00, 0x00, 0x00},
              {0xbd, 0x37, 0x86, 0x35}, {0x00, 0x0a, 0x00, 0x00}};
    d.grid = 128;
    d.group = 128;
    double g1 = 0.0;
    if (!ctx.kernel_run_batch({d}, &err, &g1)) {
      std::fprintf(stderr, "amg early-batch2: %s\n", err.c_str());
      return 1;
    }
    const float *h2 = reinterpret_cast<const float *>(
        arena + plan.regions[2].offset + 10240);
    /* w was rewritten by repack after our memcpy; derive expected from
     * what the kernel actually read */
    const float *wread = reinterpret_cast<const float *>(
        arena + 388966400ull);
    const float e20 = xin[0] * inv * wread[0];
    std::fprintf(stderr,
                 "amg early-batch2(post-repack): gpu=%.3fms h[0]=%g "
                 "(expect %g, w0=%g)\n",
                 g1 * 1e3, double(h2[0]), double(e20), double(wread[0]));
  }

  const std::string text =
      std::string("<|im_start|>user\n") + ptext + "<|im_end|>\n<|im_start|>assistant\n";
  std::vector<int32_t> ids = tok.encode(text);
  if (ids.size() > 32) ids.resize(32);
  const uint32_t last = uint32_t(ids.size() - 1);

  /* CPU pass (snapshots the final position after each layer). */
  std::vector<std::vector<float>> snap_cpu;
  for (uint32_t p = 0; p <= last; ++p) {
    if (!amg::forward_cpu(g, hp, arena, L, uint32_t(ids[p]), p, &err,
                          p == last ? &snap_cpu : nullptr)) {
      std::fprintf(stderr, "amg fwdcmp: cpu: %s\n", err.c_str());
      return 1;
    }
  }
  if (getenv("AMG_EARLY_BATCH3")) {
    /* post-CPU-mirror probe: same dispatch after forward_cpu ran.
     * Bisects CPU-mirror as the poisoning step. */
    amg::KernelDispatch d;
    d.name = "amg_rmsnorm_multi_f32";
    d.buffers = {ctx.arena_buffer_id(), ctx.arena_buffer_id(),
                 ctx.arena_buffer_id()};
    std::vector<float> xin(2560);
    for (uint32_t i = 0; i < 2560; ++i)
      xin[i] = -0.5f + float(i % 13) / 13.0f;
    std::memcpy(arena + plan.regions[2].offset, xin.data(), 2560 * 4);
    double ss = 0.0;
    for (uint32_t i = 0; i < 2560; ++i) ss += double(xin[i]) * double(xin[i]);
    const float inv = float(1.0 / std::sqrt(ss / 2560.0 + 1e-6));
    d.offsets = {plan.regions[2].offset,
                 388966400ull,
                 plan.regions[2].offset + 10240};
    d.args = {{0x00, 0x0a, 0x00, 0x00}, {0x01, 0x00, 0x00, 0x00},
              {0xbd, 0x37, 0x86, 0x35}, {0x00, 0x0a, 0x00, 0x00}};
    d.grid = 128;
    d.group = 128;
    double g2 = 0.0;
    if (!ctx.kernel_run_batch({d}, &err, &g2)) {
      std::fprintf(stderr, "amg early-batch3: %s\n", err.c_str());
      return 1;
    }
    const float *h3 = reinterpret_cast<const float *>(
        arena + plan.regions[2].offset + 10240);
    const float *wread3 = reinterpret_cast<const float *>(
        arena + 388966400ull);
    const float e30 = xin[0] * inv * wread3[0];
    std::fprintf(stderr,
                 "amg early-batch3(post-cpu): gpu=%.3fms h[0]=%g "
                 "(expect %g, w0=%g)\n",
                 g2 * 1e3, double(h3[0]), double(e30), double(wread3[0]));
  }
  const uint32_t vocab = hp.vocab_size;
  std::vector<float> cpu_logits(
      reinterpret_cast<const float *>(arena + L.act_base + L.logits),
      reinterpret_cast<const float *>(arena + L.act_base + L.logits) + vocab);
  auto argmax_of = [&](const std::vector<float> &v) {
    int32_t best = 0;
    float bv = v[0];
    for (uint32_t i = 1; i < v.size(); ++i) {
      if (v[i] > bv) {
        bv = v[i];
        best = int32_t(i);
      }
    }
    return best;
  };
  const int32_t cpu_top = argmax_of(cpu_logits);

  /* GPU pass on the same arena state. */
  std::vector<std::vector<float>> snap_gpu;
  for (uint32_t p = 0; p <= last; ++p) {
    if (!amg::forward_once(g, hp, ctx, arena, ctx.arena_buffer_id(), L,
                           uint32_t(ids[p]), p, &err,
                           p == last ? &snap_gpu : nullptr)) {
      std::fprintf(stderr, "amg fwdcmp: gpu: %s\n", err.c_str());
      return 1;
    }
  }
  const int32_t gpu_top = amg::greedy_argmax(arena, L, vocab);

  std::printf("cpu argmax: %d [%s]  gpu argmax: %d [%s]\n", cpu_top,
              tok.token_text(cpu_top).c_str(), gpu_top,
              tok.token_text(gpu_top).c_str());
  int first_bad = -1;
  for (size_t l = 0; l < snap_cpu.size(); ++l) {
    double worst = 0.0;
    if (l == 0) {
      std::printf(" snap0(cpu): %g %g %g %g | (gpu): %g %g %g %g sizes %zu/%zu\n",
                  snap_cpu[0].size() ? snap_cpu[0][0] : 0.f,
                  snap_cpu[0].size() > 1 ? snap_cpu[0][1] : 0.f,
                  snap_cpu[0].size() > 2 ? snap_cpu[0][2] : 0.f,
                  snap_cpu[0].size() > 3 ? snap_cpu[0][3] : 0.f,
                  snap_gpu[0].size() ? snap_gpu[0][0] : 0.f,
                  snap_gpu[0].size() > 1 ? snap_gpu[0][1] : 0.f,
                  snap_gpu[0].size() > 2 ? snap_gpu[0][2] : 0.f,
                  snap_gpu[0].size() > 3 ? snap_gpu[0][3] : 0.f,
                  snap_cpu[0].size(), snap_gpu[0].size());
    }
    for (size_t i = 0; i < snap_cpu[l].size(); ++i) {
      const double denom = std::max(1.0, std::fabs(double(snap_cpu[l][i])));
      const double e = std::fabs(double(snap_cpu[l][i]) - double(snap_gpu[l][i])) / denom;
      if (e > worst) worst = e;
    }
    std::printf("layer %2zu: max rel err %.3g%s\n", l, worst,
                worst > 1e-2 ? "  <-- DIVERGENT" : "");
    if (worst > 1e-2 && first_bad < 0) first_bad = int(l);
  }
  if (first_bad >= 0) {
    std::printf("first divergent layer: %d\n", first_bad);
    return 1;
  }
  std::printf("all layers match\n");
  return 0;
}

static int cmd_bench_decode(const char *path, uint32_t tokens, uint32_t max_ctx) {
  std::string err;
  amg::GgufFile f = amg::gguf_parse(path, &err);
  if (!f.version()) {
    std::fprintf(stderr, "amg bench: %s\n", err.c_str());
    return 1;
  }
  amg::Tokenizer tok;
  if (!tok.build(f, &err)) {
    std::fprintf(stderr, "amg bench: %s\n", err.c_str());
    return 1;
  }
  amg_config cfg{};
  cfg.model_path = path;
  cfg.max_context_tokens = max_ctx;
  amg_status st = AMG_OK;
  amg_model *m = amg_init(&cfg, &st);
  if (!m) {
    std::fprintf(stderr, "amg bench: %s\n", amg_status_string(st));
    return 1;
  }

  /* Prefill a short fixed prompt, then time a pure decode loop feeding
   * greedy argmax back in (synthetic continuation). */
  const std::string prompt = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
  std::vector<int32_t> ids = tok.encode(prompt);
  amg_result res{};
  {
    amg_step step{AMG_STEP_PREFILL, ids.data(), uint32_t(ids.size()), 0};
    if (amg_execute(m, &step) != AMG_OK || amg_synchronize(m, &res) != AMG_OK) {
      std::fprintf(stderr, "amg bench: prefill failed\n");
      amg_free(m);
      return 1;
    }
  }
  const uint32_t vocab = tok.vocab_size();
  auto argmax = [&](const float *lg) -> int32_t {
    int32_t best = 0;
    float bv = lg[0];
    for (uint32_t i = 1; i < vocab; ++i) {
      if (lg[i] > bv) {
        bv = lg[i];
        best = int32_t(i);
      }
    }
    return best;
  };

  /* One warm-up step (shader/JIT settle), then timed loop. */
  int32_t next = argmax(res.logits);
  uint32_t pos = uint32_t(ids.size());
  {
    amg_step step{AMG_STEP_DECODE, &next, 1, pos};
    amg_execute(m, &step);
    amg_synchronize(m, &res);
    ++pos;
    next = argmax(res.logits);
  }

  const auto t0 = std::chrono::steady_clock::now();
  double gpu_total = 0.0;
  for (uint32_t n = 0; n < tokens; ++n) {
    amg_step step{AMG_STEP_DECODE, &next, 1, pos};
    if (amg_execute(m, &step) != AMG_OK || amg_synchronize(m, &res) != AMG_OK) {
      std::fprintf(stderr, "amg bench: decode failed at %u\n", pos);
      amg_free(m);
      return 1;
    }
    double g = 0.0;
    amg_last_gpu_seconds(m, &g);
    gpu_total += g;
    ++pos;
    next = argmax(res.logits);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double secs = std::chrono::duration<double>(t1 - t0).count();

  std::printf("decode: %u tokens in %.3fs -> %.1f tok/s (batch-1, pos %u)\n",
              tokens, secs, tokens / secs, pos - 1);
  std::printf("gpu time: %.1f%% (%.2f ms/token gpu, %.2f ms/token wall)\n",
              secs > 0 ? 100.0 * gpu_total / secs : 0.0,
              1000.0 * gpu_total / tokens, 1000.0 * secs / tokens);
  amg_free(m);
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    usage();
    return 2;
  }
  const std::string cmd = argv[1];
  if (cmd == "probe") return cmd_probe();
  if (cmd == "info" && argc >= 3) {
    const uint32_t max_ctx =
        argc >= 4 ? uint32_t(std::strtoul(argv[3], nullptr, 10)) : 32768;
    return cmd_info(argv[2], max_ctx);
  }
  if (cmd == "bench" && argc >= 3 && std::string(argv[2]) == "--selftest") {
    return cmd_selftest();
  }
  if (cmd == "bench" && argc >= 4 && std::string(argv[2]) == "--decode") {
    uint32_t tokens = 32, max_ctx = 2048;
    for (int a = 4; a < argc; ++a) {
      const std::string opt = argv[a];
      if (opt == "--tokens" && a + 1 < argc) {
        tokens = uint32_t(std::strtoul(argv[++a], nullptr, 10));
      } else if (opt == "--max-ctx" && a + 1 < argc) {
        max_ctx = uint32_t(std::strtoul(argv[++a], nullptr, 10));
      }
    }
    return cmd_bench_decode(argv[3], tokens, max_ctx);
  }
  if (cmd == "demo-fixture" && argc >= 3) return cmd_fixture(argv[2]);
  if (cmd == "load" && argc >= 3) {
    const uint32_t max_ctx =
        argc >= 4 ? uint32_t(std::strtoul(argv[3], nullptr, 10)) : 32768;
    return cmd_load(argv[2], max_ctx);
  }
  if (cmd == "tokenize" && argc >= 4) {
    bool json_out = false, show_pre = false;
    const char *path = nullptr;
    const char *text = nullptr;
    for (int a = 2; a < argc; ++a) {
      const std::string arg = argv[a];
      if (arg == "--json") json_out = true;
      else if (arg == "--pre") show_pre = true;
      else if (!path) path = argv[a];
      else if (!text) text = argv[a];
      else {
        std::fprintf(stderr, "amg tokenize: unexpected argument '%s'\n", arg.c_str());
        return 2;
      }
    }
    if (!path || !text) {
      std::fprintf(stderr, "amg tokenize: need <file.gguf> and <text>\n");
      return 2;
    }
    return cmd_tokenize(path, json_out, show_pre, text);
  }
  if (cmd == "fwdcmp" && argc >= 3) {
    const char *prompt = "Say hello.";
    uint32_t gen_tokens = 0;
    for (int a = 3; a < argc; ++a) {
      const std::string opt = argv[a];
      if (opt == "--prompt" && a + 1 < argc) prompt = argv[++a];
      else if (opt == "--gen" && a + 1 < argc) {
        gen_tokens = uint32_t(std::strtoul(argv[++a], nullptr, 10));
      }
    }
    if (gen_tokens > 0) return cmd_fwdcmp(argv[2], prompt, gen_tokens);
    return cmd_fwdcmp_full(argv[2], prompt);
  }
  if (cmd == "fwdcmp-batch" && argc >= 3) {
    const char *prompt = "Say hello.";
    for (int a = 3; a < argc; ++a) {
      if (std::string(argv[a]) == "--prompt" && a + 1 < argc) prompt = argv[++a];
    }
    return cmd_fwdcmp_batch(argv[2], prompt);
  }
  if (cmd == "chat" && argc >= 3) {
    const char *path = argv[2];
    const char *prompt = nullptr;
    uint32_t max_tokens = 128, max_ctx = 2048;
    bool quiet = false;
    for (int a = 3; a < argc; ++a) {
      const std::string opt = argv[a];
      if (opt == "--prompt" && a + 1 < argc) prompt = argv[++a];
      else if (opt == "--max-tokens" && a + 1 < argc)
        max_tokens = uint32_t(std::strtoul(argv[++a], nullptr, 10));
      else if (opt == "--max-ctx" && a + 1 < argc)
        max_ctx = uint32_t(std::strtoul(argv[++a], nullptr, 10));
      else if (opt == "--quiet") quiet = true;
      else {
        std::fprintf(stderr, "amg chat: unknown option '%s'\n", opt.c_str());
        return 2;
      }
    }
    if (!prompt) {
      std::fprintf(stderr, "amg chat: --prompt is required (REPL arrives later)\n");
      return 2;
    }
    return cmd_chat(path, prompt, max_tokens, max_ctx, quiet);
  }
  if (cmd == "specc" && argc >= 4) {
    const char *prompt = nullptr;
    uint32_t max_tokens = 128, max_ctx = 2048, k = 4;
    bool check = false, quiet = false;
    for (int a = 4; a < argc; ++a) {
      const std::string opt = argv[a];
      if (opt == "--prompt" && a + 1 < argc) prompt = argv[++a];
      else if (opt == "--max-tokens" && a + 1 < argc)
        max_tokens = uint32_t(std::strtoul(argv[++a], nullptr, 10));
      else if (opt == "--max-ctx" && a + 1 < argc)
        max_ctx = uint32_t(std::strtoul(argv[++a], nullptr, 10));
      else if (opt == "--k" && a + 1 < argc)
        k = uint32_t(std::strtoul(argv[++a], nullptr, 10));
      else if (opt == "--check") check = true;
      else if (opt == "--quiet") quiet = true;
      else {
        std::fprintf(stderr, "amg specc: unknown option '%s'\n", opt.c_str());
        return 2;
      }
    }
    if (!prompt) {
      std::fprintf(stderr,
                   "amg specc: --prompt is required\n");
      return 2;
    }
    return cmd_specc(argv[2], argv[3], prompt, max_tokens, k, check, quiet,
                     max_ctx);
  }
  if (cmd == "version") {
    std::printf("amg 0.1.0 (P0)\n");
    return 0;
  }
  usage();
  return 2;
}
