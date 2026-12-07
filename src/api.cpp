/*
 * amg -- Metal-native LLM inference runtime for Apple Silicon.
 * Public C API implementation (P0): init/plan/arena + introspection.
 * amg_execute/amg_synchronize land in P1 (dense end-to-end).
 *
 * Copyright 2026 amg contributors
 * Licensed under the Apache License, Version 2.0 -- see LICENSE.
 */
#include "amg/amg.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "amg_metallib.h" /* generated: amg::embedded::metallib */
#include "forward.hpp"
#include "gguf.hpp"
#include "metal.hpp"
#include "model.hpp"
#include "model_plan.hpp"

#include <chrono>
#include <cstring>
#include <new>

struct amg_model {
  std::string path;
  amg::GgufFile gguf;
  amg::ModelHyperparams hp;
  amg::ModelPlan plan;
  amg::ModelGraph graph;
  amg::ForwardLayout fwd;
  std::unique_ptr<amg::MetalContext> metal;
  amg_model_info info{};
  /* pending step (v0: execute records, synchronize runs it synchronously;
   * true async encoding arrives with P4) */
  bool pending = false;
  amg_step_kind pending_kind = AMG_STEP_DECODE;
  std::vector<int32_t> pending_tokens;
  uint32_t pending_pos = 0;
  /* P2: the built-once, patch-per-token dispatch queue */
  amg::ForwardQueue queue;
  double last_gpu_seconds = 0.0;
};

const char *amg_status_string(amg_status s) {
  switch (s) {
    case AMG_OK: return "ok";
    case AMG_ERR_INVALID_ARG: return "invalid argument";
    case AMG_ERR_IO: return "io error";
    case AMG_ERR_FORMAT: return "gguf format error";
    case AMG_ERR_UNSUPPORTED: return "unsupported feature (e.g. tensor type outside the v1 policy)";
    case AMG_ERR_METAL: return "metal error";
    case AMG_ERR_OUT_OF_MEMORY: return "out of memory";
    case AMG_ERR_NOT_IMPLEMENTED: return "not implemented yet (arrives in P1)";
  }
  return "unknown status";
}

static void copy_str(char *dst, size_t cap, const std::string &src) {
  std::snprintf(dst, cap, "%s", src.c_str());
}

static uint64_t raw_tensor_bytes(const amg::GgufFile &f) {
  uint64_t raw = 0;
  for (const auto &t : f.tensors()) raw += t.data_size;
  return raw;
}

static void fill_info(amg_model_info *out, const amg::GgufFile &f,
                      const amg::ModelHyperparams &hp, const amg::ModelPlan &plan,
                      bool allocated) {
  std::memset(out, 0, sizeof *out);
  out->gguf_version = f.version();
  copy_str(out->architecture, sizeof out->architecture, hp.architecture);
  copy_str(out->name, sizeof out->name, hp.name);
  copy_str(out->quantization, sizeof out->quantization, hp.quantization);
  out->context_length = hp.context_length;
  out->n_layers = hp.block_count;
  out->n_heads = hp.head_count;
  out->n_kv_heads = hp.head_count_kv;
  out->head_dim = hp.head_dim();
  out->embedding_length = hp.embedding_length;
  out->feed_forward_length = hp.feed_forward_length;
  out->vocab_size = hp.vocab_size;
  out->expert_count = hp.expert_count;
  out->expert_used = hp.expert_used_count;
  out->expert_ffn_length = hp.expert_feed_forward_length;
  out->n_tensors = f.tensor_count();
  out->tensor_bytes_raw = raw_tensor_bytes(f);
  const uint32_t n = hp.valid ? uint32_t(plan.regions.size()) : 0;
  out->n_regions = n < 8 ? n : 8;
  for (uint32_t i = 0; i < out->n_regions; ++i) {
    copy_str(out->regions[i].name, sizeof out->regions[i].name, plan.regions[i].name);
    out->regions[i].offset = plan.regions[i].offset;
    out->regions[i].bytes = plan.regions[i].bytes;
  }
  out->arena_bytes = plan.total;
  out->arena_allocated = allocated ? 1 : 0;
}

static bool read_file_bytes(const char *path, std::vector<unsigned char> &out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  f.seekg(0, std::ios::end);
  const std::streamoff n = f.tellg();
  f.seekg(0, std::ios::beg);
  if (n < 0) return false;
  out.resize(size_t(n));
  if (n) f.read(reinterpret_cast<char *>(out.data()), n);
  return f.good() || n == 0;
}

amg_status amg_model_info_from_path(const char *gguf_path, uint32_t max_context,
                                    amg_model_info *out) {
  if (!gguf_path || !out) return AMG_ERR_INVALID_ARG;
  std::string err;
  amg::GgufFile f = amg::gguf_parse(gguf_path, &err);
  if (!f.version()) {
    std::fprintf(stderr, "amg: %s\n", err.c_str());
    return AMG_ERR_FORMAT;
  }
  amg::ModelHyperparams hp = amg::extract_hyperparams(f);
  const uint32_t max_ctx = max_context ? max_context : 32768;
  amg::ModelPlan plan = amg::plan_arena(hp, raw_tensor_bytes(f), max_ctx);
  fill_info(out, f, hp, plan, false);
  return AMG_OK;
}

amg_model *amg_init(const amg_config *cfg, amg_status *status_out) {
  auto set = [&](amg_status s) {
    if (status_out) *status_out = s;
  };
  if (!cfg || !cfg->model_path) {
    set(AMG_ERR_INVALID_ARG);
    return nullptr;
  }

  auto *m = new amg_model();
  m->path = cfg->model_path;

  std::string err;
  m->gguf = amg::gguf_parse(cfg->model_path, &err);
  if (!m->gguf.version()) {
    std::fprintf(stderr, "amg: gguf: %s\n", err.c_str());
    set(AMG_ERR_FORMAT);
    delete m;
    return nullptr;
  }

  /* v1 tensor-type policy: Q4_K_M and Q8_0 family only. */
  for (const auto &t : m->gguf.tensors()) {
    if (!amg::tensor_type_supported(t.type)) {
      std::fprintf(stderr, "amg: unsupported tensor type %s (%u) in '%s'\n",
                   amg::ggml_type_name(t.type), t.type, t.name.c_str());
      set(AMG_ERR_UNSUPPORTED);
      delete m;
      return nullptr;
    }
  }

  m->hp = amg::extract_hyperparams(m->gguf);

  /* Build the execution graph (v0: qwen3 dense). This is what later
   * phases execute; unsupported architectures stop here. */
  if (!m->graph.build(m->gguf, m->hp, &err)) {
    std::fprintf(stderr, "amg: graph: %s\n", err.c_str());
    set(AMG_ERR_UNSUPPORTED);
    delete m;
    return nullptr;
  }

  const uint32_t max_ctx = cfg->max_context_tokens ? cfg->max_context_tokens : 32768;
  m->plan = amg::plan_arena(m->hp, m->graph.weights_bytes(), max_ctx);

  m->metal = std::make_unique<amg::MetalContext>();
  if (!m->metal->create(&err)) {
    std::fprintf(stderr, "amg: metal: %s\n", err.c_str());
    set(AMG_ERR_METAL);
    delete m;
    return nullptr;
  }

  if (!m->metal->arena_create(m->plan.total, &err)) {
    std::fprintf(stderr, "amg: arena: %s\n", err.c_str());
    set(AMG_ERR_OUT_OF_MEMORY);
    delete m;
    return nullptr;
  }

  const unsigned char *lib_data = nullptr;
  size_t lib_len = 0;
  std::vector<unsigned char> lib_bytes;
  if (cfg->metallib_path) {
    if (!read_file_bytes(cfg->metallib_path, lib_bytes)) {
      std::fprintf(stderr, "amg: cannot read metallib '%s'\n", cfg->metallib_path);
      set(AMG_ERR_IO);
      delete m;
      return nullptr;
    }
    lib_data = lib_bytes.data();
    lib_len = lib_bytes.size();
  } else {
    lib_data = amg::embedded::metallib;
    lib_len = amg::embedded::metallib_len;
  }
  if (!m->metal->metallib_load(lib_data, lib_len, &err)) {
    std::fprintf(stderr, "amg: metallib: %s\n", err.c_str());
    set(AMG_ERR_METAL);
    delete m;
    return nullptr;
  }

  /* Load + compile every pipeline the forward pass needs, up front. */
  static const char *kForwardKernels[] = {
      "amg_rmsnorm_multi_f32", "amg_rope_neox_f32", "amg_attn_gqa_simple_f32", "amg_attn_flash_f32", "amg_gemv_qkv", "amg_gemv_q4_k_acc", "amg_qknorm_rope_f32",
      "amg_add_f32",           "amg_swiglu_f32",    "amg_kv_write_f32",
      "amg_attn_scores_f32",    "amg_attn_softmax_f32", "amg_attn_av_f32", "amg_gemm_q8_0_m", "amg_gemm_q4_k_m", "amg_gemm_q6_k_m", "amg_attn_scores_m", "amg_attn_softmax_m", "amg_attn_av_m", "amg_rope_m_f32", "amg_kv_write_m_f32", "amg_gemv_f16", "amg_gemm_f16_m",
      "amg_gemv_q8_0",         "amg_gemv_q4_k",     "amg_gemv_q6_k",
      "amg_gemv_f32", "amg_moe_topk_f32", "amg_moe_gateup_q4k", "amg_moe_gateup_q4k_pre", "amg_moe_down_q6k", "amg_moe_down_q4k", "amg_moe_down_q4k_pre", "amg_moe_down_q6k_pre", "amg_gemv_q6_k_pre", "amg_gemm_q6_k_m_pre",
      "amg_gemv_q4_k_pre", "amg_gemv_q4_k_acc_pre", "amg_gemv_qkv_pre", "amg_gemm_q4_k_m_pre",
      "amg_moe_combine",
      "amg_dequant_q8_0",      "amg_dequant_q4_k",  "amg_dequant_q6_k",
  };
  for (const char *k : kForwardKernels) {
    if (!m->metal->kernel_load(k, &err)) {
      std::fprintf(stderr, "amg: %s\n", err.c_str());
      set(AMG_ERR_METAL);
      delete m;
      return nullptr;
    }
  }

  std::vector<amg::ArenaRegionSpec> regs;
  regs.reserve(m->plan.regions.size());
  for (const auto &r : m->plan.regions) {
    regs.push_back({r.name, r.offset, r.bytes});
  }
  m->metal->arena_set_regions(std::move(regs));

  /* Repack the weights into the arena (region 0 is the weights region)
   * and verify the copy against the mmap'd source. */
  uint8_t *weights_base =
      static_cast<uint8_t *>(m->metal->arena_ptr()) + m->plan.regions[0].offset;
  const auto t0 = std::chrono::steady_clock::now();
  const uint64_t copied = m->graph.repack(weights_base, &err);
  const auto t1 = std::chrono::steady_clock::now();
  if (!m->graph.verify(weights_base, &err)) {
    std::fprintf(stderr, "amg: repack: %s\n", err.c_str());
    set(AMG_ERR_METAL);
    delete m;
    return nullptr;
  }
  const double repack_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double gbps = repack_ms > 0 ? double(copied) / (repack_ms / 1e3) / 1e9 : 0.0;
  std::fprintf(stderr,
               "amg: repacked %llu tensors (%.2f GiB) in %.1f ms (%.1f GB/s), "
               "verified\n",
               (unsigned long long)m->graph.n_tensors(),
               double(copied) / (1024.0 * 1024 * 1024), repack_ms, gbps);

  /* Forward layout (activation slots + KV cache geometry). */
  if (!m->fwd.build(m->hp, m->plan, max_ctx)) {
    std::fprintf(stderr, "amg: activation layout exceeds the planned region\n");
    set(AMG_ERR_OUT_OF_MEMORY);
    delete m;
    return nullptr;
  }

  fill_info(&m->info, m->gguf, m->hp, m->plan, true);
  set(AMG_OK);
  return m;
}

amg_status amg_execute(amg_model *m, const amg_step *step) {
  if (!m || !step || !step->tokens || step->n_tokens == 0) {
    return AMG_ERR_INVALID_ARG;
  }
  if (uint64_t(step->start_pos) + step->n_tokens > m->fwd.max_ctx) {
    return AMG_ERR_INVALID_ARG; /* beyond planned KV capacity */
  }
  m->pending_kind = step->kind;
  m->pending_tokens.assign(step->tokens, step->tokens + step->n_tokens);
  m->pending_pos = step->start_pos;
  m->pending = true;
  return AMG_OK;
}

amg_status amg_synchronize(amg_model *m, amg_result *out) {
  if (!m) return AMG_ERR_INVALID_ARG;
  if (!m->pending) return AMG_ERR_INVALID_ARG;

  uint8_t *arena = static_cast<uint8_t *>(m->metal->arena_ptr());
  const uint64_t arena_id = m->metal->arena_buffer_id();
  std::string err;
  m->last_gpu_seconds = 0.0;
  for (uint32_t i = 0; i < m->pending_tokens.size(); ++i) {
    if (m->pending_kind == AMG_STEP_SPEC_VERIFY) {
      /* P4: one batched pass over all pending tokens (the verify batch);
       * logits[m] at fwd.blogits + m*vocab. */
      const uint32_t mc = uint32_t(m->pending_tokens.size());
      double batch_gpu = 0.0;
      if (!amg::forward_batch(m->graph, m->hp, *m->metal, arena, arena_id,
                              m->fwd, m->pending_tokens.data(), mc,
                              m->pending_pos, &err, &batch_gpu)) {
        std::fprintf(stderr, "amg: verify: %s\n", err.c_str());
        return AMG_ERR_METAL;
      }
      m->last_gpu_seconds = batch_gpu;
      break;
    }
    double step_gpu = 0.0;
    if (!amg::forward_once(m->graph, m->hp, *m->metal, arena, arena_id, m->fwd,
                           uint32_t(m->pending_tokens[i]), m->pending_pos + i,
                           &err, nullptr, &m->queue, &step_gpu)) {
      std::fprintf(stderr, "amg: forward: %s\n", err.c_str());
      return AMG_ERR_METAL;
    }
    m->last_gpu_seconds += step_gpu;
  }
  m->pending = false;
  if (out) {
    if (m->pending_kind == AMG_STEP_SPEC_VERIFY) {
      /* Rows of [vocab] logits, one per submitted token: row m is the
       * target's distribution for position start_pos + m + 1. */
      out->logits =
          reinterpret_cast<float *>(arena + m->fwd.act_base + m->fwd.blogits);
      out->n_logits = uint32_t(m->pending_tokens.size());
    } else {
      out->logits =
          reinterpret_cast<float *>(arena + m->fwd.act_base + m->fwd.logits);
      out->n_logits = 1;
    }
    out->n_accepted = 0; /* acceptance is the driver's job (it sees drafts) */
  }
  return AMG_OK;
}

void amg_free(amg_model *m) { delete m; }

/* GPU execution time of the last amg_synchronize (all its steps). */
amg_status amg_last_gpu_seconds(amg_model *m, double *out) {
  if (!m || !out) return AMG_ERR_INVALID_ARG;
  *out = m->last_gpu_seconds;
  return AMG_OK;
}

amg_status amg_model_get_info(amg_model *m, amg_model_info *out) {
  if (!m || !out) return AMG_ERR_INVALID_ARG;
  *out = m->info;
  return AMG_OK;
}
