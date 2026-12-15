// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Copyright 2026 MistVVK and XeStrata contributors
// XESTRATA_CONTRIB_DUMP (diagnostic, off unless the variable names a file): per verify window, MoE layer and
// token, checksums of the tensors bracketing one transformer block, in execution order:
//   5 MIXIN   mixed_ after gr_read_group(0): the layer's input (the hyper-connection mix of earlier writes)
//   1 HOST    each CPU-lane row as the pool wrote it into the mapped h_ymiss (with route expert id + weight)
//   2 HITS    each GPU-lane row in hit_out() as the device left it
//   4 ATTN    attn32_ before the o-projection (the QSA layers; the GDN layers carry no stage 4)
//   6 MIXATT  mixed_ after gr_read_group(1): attention's output folded into the stream
//   7 LOGITS  the router's logits before the top-10
//   8 SHARED  the shared expert's down rows (combine's shared term, unscaled when the gate folds in)
//   9 WDEV    the device's per-token route weights (the rows the doorbell copies for the pool)
//  12 SHGATE  the shared gate's scalar (the combine scales the shared rows by it when STRATA_LFUSE_GATE folds)
//  11 PARTS  the parts rows as the device copied them out of the mapped h_ymiss (combine's CPU-lane reads)
//  10 PLAN    the pool's published plan counters (host): [0..3] per (layer, group), the lane membership
//   3 BO      the combine's output row
// Comparing the same (win,pos,layer,t[,slot]) across two identical requests localizes the first divergence to a
// segment between two anchors: a differing checksum is a differing row (the device sums fold in a fixed order,
// so they never differ by order alone).  HOST/HITS rows the run's plan did not write hold other windows' data
// and differ innocuously; treat their huge deltas as lane-membership changes, their small deltas as compute.
// The device sums launch only while the dump is open AND the window is eager (XESTRATA_VERIFY_EAGER=1): nothing
// is added into a captured graph.  Host-lane rows need no stream and record in every mode.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

namespace strata {
namespace gpu {
using Stream = void*;
}
namespace core {

struct ContribRecord {
    std::uint32_t win = 0;    ///< window ordinal within the process (both runs count alike)
    std::uint32_t pos = 0;    ///< the window's pos0
    std::int32_t layer = -1;
    std::int32_t stage = 0;   ///< 1 HOST, 2 HITS, 3 BO, 4 ATTN, 5 MIXIN, 6 MIXATT, 7 LOGITS, 8 SHARED, 9 WDEV,
                              ///< 10 PLAN, 11 PARTS, 12 SHGATE
    std::int32_t t = 0;       ///< the record's token (absolute position in the conversation)
    std::int32_t expert = -1; ///< HOST: the routed expert; HITS/PARTS: the route slot j; PLAN: the counter index
    float weight = 0.0f;      ///< HOST: the router weight; others: unused
    double sum = 0.0;         ///< ordered float32 row sum (as double, no further folding)
};
static_assert(sizeof(ContribRecord) == 40, "the dump's record layout is its file format");

class ContribTrace {
  public:
    static ContribTrace& instance();

    /// Read XESTRATA_CONTRIB_DUMP / XESTRATA_VERIFY_EAGER, open the dump (truncating). Once per process.
    void init();
    bool enabled() const { return on_; }
    bool device_ok() const { return device_ok_; }   ///< dump open AND eager: device stages may launch

    /// Staging for the device sums: `max_t` tokens, `k` routes each. Allocates once on first use.
    bool ensure(std::int64_t max_t, std::int64_t k);

    void note_window(std::uint32_t pos);   ///< the verifier's window head: advances the window ordinal
    std::uint32_t window() const { return win_; }

    /// From MoeWindow::answer right after the pool returned (host): rows [tb, tb + n) x K of `ymiss`, with the
    /// doorbell's ids and weights.  Queued until the layer's flush (written at once when no device stages run).
    void host_rows(std::int64_t layer, std::int32_t tb, std::int32_t n, const float* ymiss, const std::int32_t* ids,
                   const float* w, std::int64_t N, std::int64_t K);

    /// From MoeWindow::answer after the pool published this group's plan (host): the four plan counters as records
    /// (one per counter, expert = the counter index; the token is the group's window head).  Written at once.
    void host_plan(std::int64_t layer, int grp, const std::int32_t* counts);

    /// Launch a stage's device row sums on `cs` into its staging: stages 2 and 11 read `n` * K rows of width
    /// `width`, the others `n` rows.  No sync, no records yet.  One slot per stage: a layer launches each once.
    void launch(std::int32_t stage, std::int64_t layer, std::int32_t tb, std::int32_t n, const float* p,
                std::int64_t width, gpu::Stream cs);

    /// Sync `cs` once (the sums landed), drain the queued HOST rows, read every armed staging, append records.
    /// Records carry the last launch_* calls' layer.
    void flush(gpu::Stream cs);

  private:
    ContribTrace() = default;
    struct Slot {
        float* h = nullptr;
        float* m = nullptr;
        std::int32_t tb = 0, n = 0;
        std::int64_t layer = -1;
        std::int32_t k = 0;   ///< stage 2 rows are n * k
    };
    void drain_locked();

    std::mutex mu_;
    std::FILE* f_ = nullptr;
    bool on_ = false;
    bool device_ok_ = false;
    bool alloc_failed_ = false;
    std::uint32_t win_ = 0;
    std::uint32_t pos_ = 0;
    std::vector<ContribRecord> pend_;
    Slot s_[16];              ///< indexed by stage
    std::int64_t cap_rows_ = 0;   ///< HITS/PARTS capacity (max_t * k)
    std::int64_t cap_tok_ = 0;    ///< the others' capacity (max_t)
    std::int64_t K_ = 0;
};

}  // namespace core
}  // namespace strata
