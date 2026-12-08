/* P1.4: the step loop. One full forward pass through the model:
 * embed -> 36x(norm -> QKV -> QK-norm -> RoPE -> KV-write -> GQA-attn ->
 * o-proj -> residual -> norm -> SwiGLU-FFN -> residual) -> norm -> lm-head.
 *
 * All data lives in the unified arena; every kernel is dispatched on the
 * GPU with per-dispatch completion waits (correctness-first; the fused,
 * pre-encoded, single-submit-per-step design lands in P2/P4).
 */
#pragma once

#include <cstdint>
#include <string>

#include "metal.hpp"
#include "model.hpp"
#include "model_plan.hpp"

namespace amg {

struct ForwardLayout {
  /* Region bases (absolute arena offsets). */
  uint64_t weights_base = 0;
  uint64_t kv_base = 0;
  uint64_t act_base = 0;

  /* Activation slots (act_base-relative, bytes). */
  uint64_t x = 0, h = 0, q = 0, k = 0, v = 0, attn = 0, o = 0, norm = 0;
  uint64_t gate = 0, up = 0, act = 0, logits = 0;
  uint64_t scores = 0, denom = 0; /* P2 attention scratch */
  /* P4 batch slots: M<=8 parallel activation streams for the verify pass. */
  uint64_t bx = 0, bh = 0, bq = 0, bk = 0, bv = 0, battn = 0, bo = 0;
  uint64_t bnorm = 0, bgate = 0, bup = 0, bact = 0, blogits = 0;
  uint64_t bscores = 0, bdenom = 0;
  /* P3 MoE scratch: router output (ids + weights) and per-slot expert
   * activations. Reused by every layer (dispatch order guarantees the
   * route is consumed before the next layer's route overwrites it). */
  uint64_t moe_ids = 0, moe_wts = 0, moe_rlogits = 0;
  uint64_t moe_gate = 0, moe_up = 0, moe_act = 0, moe_outs = 0;
  static constexpr uint32_t kMaxVerifyM = 8;
  uint64_t act_bytes = 0;

  /* KV cache geometry (kv_base-relative). */
  uint64_t kv_layer_stride = 0; /* bytes per layer (k half + v half) */
  uint64_t kv_half = 0;         /* bytes of one k (or v) half per layer */
  uint64_t kv_row = 0;          /* bytes per position: nkv * hd * 4 */

  uint32_t max_ctx = 0;

  uint64_t kv_k(uint32_t layer) const { return kv_base + layer * kv_layer_stride; }
  uint64_t kv_v(uint32_t layer) const {
    return kv_base + layer * kv_layer_stride + kv_half;
  }

  bool build(const ModelHyperparams &hp, const ModelPlan &plan, uint32_t max_ctx);
};

/* Pre-built dispatch queue for one decode step. The queue is identical
 * every token except position-dependent scalars (rope pos, kv-write pos,
 * attention n_pos), which are patched in place before each submit. This
 * is the stepping stone to P4's fully pre-encoded ICB. */
struct ForwardQueue {
  enum PatchKind : uint8_t {
    kPosF32,
    kPosU32,
    kNposU32,
    kNposPairU32,
    kNposQuadU32 /* uint4 cfg: n_pos at byte offset 12 (.w) */,
    kGridNpos /* grid = mult * n_pos */
  };
  struct Patch {
    uint32_t dispatch;
    uint32_t arg; /* arg index, or multiplier for kGridNpos */
    uint8_t kind;
  };
  std::vector<KernelDispatch> q;
  std::vector<Patch> patches;
  bool built = false;

  /* P3.2 ICB: the queue encoded once into an indirect command buffer.
   * Position fields become args-pool byte offsets (slots); grids are
   * baked, so a queue with any kGridNpos patch cannot use the ICB. */
  uint64_t icb_id = 0;
  std::vector<amg::IcbPatchSlot> icb_slots;
  bool icb_encoded = false;
  uint64_t pos_block = 0; /* arena: [n_pos, pos, posf] live device state */

  void reset() {
    q.clear();
    patches.clear();
    built = false;
    icb_id = 0;
    icb_slots.clear();
    icb_encoded = false;
  }
};

/* Run one token at position pos through the model. KV entries for
 * positions 0..pos must already be written (this call writes pos). Logits
 * land in the arena at act_base + layout.logits. If snap is non-null,
 * a copy of the residual stream x is appended after every layer (debug). */
bool forward_once(const ModelGraph &g, const ModelHyperparams &hp,
                  MetalContext &ctx, uint8_t *arena, uint64_t arena_id,
                  const ForwardLayout &layout, uint32_t token, uint32_t pos,
                  std::string *err,
                  std::vector<std::vector<float>> *snap = nullptr,
                  ForwardQueue *queue = nullptr, double *gpu_seconds = nullptr);

/* P4: batched verify pass — m_count tokens at start..start+m_count-1 in
 * one dispatch batch. Logits[m] at layout.blogits + m*vocab; KV entries
 * for all m_count positions written. Queue is rebuilt per call (the CPU
 * build is noise against the GPU pass). gpu_seconds reports the measured
 * GPU execution window of the single command buffer. */
bool forward_batch(const ModelGraph &g, const ModelHyperparams &hp,
                   MetalContext &ctx, uint8_t *arena, uint64_t arena_id,
                   const ForwardLayout &layout, const int32_t *tokens,
                   uint32_t m_count, uint32_t start, std::string *err,
                   double *gpu_seconds = nullptr);

/* Full CPU mirror of the forward pass (same arena weights, exact reference
 * math). Used by `amg fwdcmp` to bisect GPU/CPU divergence layer by layer. */
bool forward_cpu(const ModelGraph &g, const ModelHyperparams &hp,
                 uint8_t *arena, const ForwardLayout &layout, uint32_t token,
                 uint32_t pos, std::string *err,
                 std::vector<std::vector<float>> *snap = nullptr);

/* Greedy argmax over the logits slot. */
int32_t greedy_argmax(const uint8_t *arena, const ForwardLayout &layout,
                      uint32_t vocab);

}  // namespace amg
