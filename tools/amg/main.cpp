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
#include "gguf.hpp"
#include "gguf_writer.hpp"
#include "metal.hpp"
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
      "  amg demo-fixture <out.gguf>               write a synthetic GGUF fixture\n"
      "  amg load <file.gguf> [max_context]        full init: parse, plan,\n"
      "                                            arena, repack + verify\n"
      "  amg tokenize <file.gguf> [--json] [--pre] <text>\n"
      "                                            BPE tokenization debug\n"
      "  amg chat                                 (arrives in P1)\n"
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
  const bool print_all = ts.size() <= 48;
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
  if (cmd == "chat") {
    std::printf("amg chat: arrives in P1 (dense end-to-end)\n");
    return 2;
  }
  if (cmd == "version") {
    std::printf("amg 0.1.0 (P0)\n");
    return 0;
  }
  usage();
  return 2;
}
