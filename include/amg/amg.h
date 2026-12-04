/*
 * amg -- a Metal-native LLM inference runtime for Apple Silicon.
 *
 * Public C API. A thin step engine: initialize a model, execute steps
 * (submit pre-encoded GPU work), synchronize (wait + read logits).
 *
 *   amg_init        -> parse GGUF, plan the unified arena, encode once,
 *                      allocate the Metal buffers.
 *   amg_execute     -> submit one step's pre-encoded command buffers.
 *   amg_synchronize -> wait for the in-flight step, expose logits.
 *   amg_free        -> tear everything down.
 *
 * The engine speaks token ids and logits. Tokenization and sampling are
 * the application's job (the amg CLI owns them in v1).
 *
 * Pre-1.0: this ABI is unstable and may change without notice.
 */
#ifndef AMG_AMG_H
#define AMG_AMG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMG_API_VERSION 0 /* unstable */

typedef enum amg_status {
    AMG_OK = 0,
    AMG_ERR_INVALID_ARG = 1,
    AMG_ERR_IO = 2,
    AMG_ERR_FORMAT = 3,
    AMG_ERR_UNSUPPORTED = 4, /* e.g. a tensor type outside the v1 policy */
    AMG_ERR_METAL = 5,
    AMG_ERR_OUT_OF_MEMORY = 6,
    AMG_ERR_NOT_IMPLEMENTED = 7,
} amg_status;

/* Human-readable message for a status code. Never NULL. */
const char *amg_status_string(amg_status s);

typedef struct amg_config {
    /* Path to a GGUF model file. Required. */
    const char *model_path;
    /* Optional: load a .metallib from this path instead of the embedded one. */
    const char *metallib_path;
    /* KV cache capacity to plan for (0 = 32768). */
    uint32_t max_context_tokens;
    /* Reserved. Must be 0. */
    uint32_t flags;
} amg_config;

typedef enum amg_step_kind {
    AMG_STEP_DECODE = 0,     /* one token through the model */
    AMG_STEP_PREFILL = 1,    /* a chunk of prompt tokens */
    AMG_STEP_SPEC_VERIFY = 2 /* spec decode: verify K drafted tokens in one
                                batch; amg_synchronize returns K logits rows
                                (n_logits == n_tokens) */
} amg_step_kind;

typedef struct amg_step {
    amg_step_kind kind;
    /* Input token ids. */
    const int32_t *tokens;
    uint32_t n_tokens;
    /* Position of tokens[0] in the KV cache. */
    uint32_t start_pos;
} amg_step;

typedef struct amg_result {
    /* Runtime-owned logits; valid after amg_synchronize until the next
     * amg_execute. Rows of vocab-sized float rows (n_logits rows). */
    float *logits;
    uint32_t n_logits;   /* rows: 1 for decode/prefill steps */
    uint32_t n_accepted; /* spec decode: accepted draft count */
} amg_result;

typedef struct amg_model amg_model;

/* Initialize a model: parse GGUF, enforce the tensor-type policy, plan and
 * allocate the unified arena, create the Metal runtime, load the kernel
 * library. Returns NULL on failure and writes *status_out (if non-NULL). */
amg_model *amg_init(const amg_config *cfg, amg_status *status_out);

/* GPU execution seconds of the last amg_synchronize (all its steps). */
amg_status amg_last_gpu_seconds(amg_model *m, double *out);/* Submit one step. Returns before the GPU finishes. */
amg_status amg_execute(amg_model *m, const amg_step *step);

/* Wait for the in-flight step and expose its logits. */
amg_status amg_synchronize(amg_model *m, amg_result *out);

/* Release the model and all GPU resources. NULL is a no-op. */
void amg_free(amg_model *m);

/* ------------------------------------------------------------------------
 * Introspection (plan-level; no GPU work beyond parsing the file).
 * ------------------------------------------------------------------------ */

typedef struct amg_region {
    char name[32];
    uint64_t offset; /* byte offset in the unified arena */
    uint64_t bytes;
} amg_region;

typedef struct amg_model_info {
    uint32_t gguf_version;
    char architecture[32];
    char name[128];
    char quantization[32];

    uint64_t context_length;
    uint32_t n_layers, n_heads, n_kv_heads, head_dim;
    uint32_t embedding_length, feed_forward_length, vocab_size;
    uint32_t expert_count, expert_used, expert_ffn_length;

    uint64_t n_tensors;
    uint64_t tensor_bytes_raw; /* sum of on-disk tensor bytes */

    amg_region regions[8];
    uint32_t n_regions;
    uint64_t arena_bytes;
    uint8_t arena_allocated; /* 1 if the MTLBuffer exists (amg_init path) */
} amg_model_info;

/* Fill *out from a GGUF path without creating a device. Returns amg_status.
 * Does not enforce the tensor-type policy (that happens in amg_init). */
amg_status amg_model_info_from_path(const char *gguf_path, uint32_t max_context,
                                    amg_model_info *out);

/* Introspect a live model handle. Returns amg_status. */
amg_status amg_model_get_info(amg_model *m, amg_model_info *out);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AMG_AMG_H */
