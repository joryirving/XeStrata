// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Copyright 2026 MistVVK and XeStrata contributors
// XESTRATA_CONTRIB_DUMP (diagnostic, off unless the variable names a file): per verify window and MoE layer,
// checksums of the contributions the combine folds and of the tensors bracketing it -
//   stage 1 HOST: each CPU-lane row as the pool wrote it into the mapped h_ymiss (host-ordered sum, with the
//                 route's expert id and weight),
//   stage 2 HITS: each GPU-lane row in hit_out() as the device left it (device-ordered fixed-form sum),
//   stage 3 BO:   the combine's output row,
//   stage 4 ATTN: the attention output row (attn32_) before the o-projection.
// Comparing the same (win,pos,layer,t[,slot]) across two identical requests localizes the first divergence:
// a HOST row that differs is a host expert-compute difference (lane rounding, CPU reduction order); a HOST row
// equal across runs while BO differs (HITS equal too) is what the device read of the mapped rows or the combine
// itself did - stale or unsynchronized data; a HITS row that differs is device expert-kernel nondeterminism;
// BO and HITS equal while ATTN differs at the next layer places the seed outside the MoE (attention or state).
// The device sums are launched only while the dump is open AND the window is eager (XESTRATA_VERIFY_EAGER=1):
// nothing is added into a captured graph, and a captured window's replay would not run the host-side flush
// anyway.  With the dump open but eager off, HOST rows are still recorded (the pool answers rings in replay
// too), written straight away.  Row sums use a fixed component order on both sides: a differing sum is a
// differing row, never a differing order.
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
    std::uint32_t win = 0;   ///< window ordinal within the process (both runs count alike)
    std::uint32_t pos = 0;   ///< the window's pos0
    std::int32_t layer = -1;
    std::int32_t stage = 0;  ///< 1 HOST row, 2 HITS row, 3 BO row, 4 ATTN row
    std::int32_t t = 0;      ///< token index within the window (tb-relative rows report the absolute t)
    std::int32_t expert = -1; ///< HOST: the routed expert; others: the route slot j
    float weight = 0.0f;     ///< HOST: the router weight; others: unused
    double sum = 0.0;        ///< ordered float32 row sum (as double, no further folding)
};
static_assert(sizeof(ContribRecord) == 40, "the dump's record layout is its file format");

class ContribTrace {
  public:
    static ContribTrace& instance();

    /// Read XESTRATA_CONTRIB_DUMP / XESTRATA_VERIFY_EAGER, open the dump (truncating). Called once per process,
    /// from the verifier's init beside the route trace.
    void init();
    bool enabled() const { return on_; }
    bool device_ok() const { return device_ok_; }   ///< dump open AND eager: device stages may launch

    /// Staging for the device sums: `max_t` tokens, `k` routes each. Allocates once on first use.
    bool ensure(std::int64_t max_t, std::int64_t k);

    void note_window(std::uint32_t pos);   ///< record_window head: advances the window ordinal
    std::uint32_t window() const { return win_; }

    /// From MoeWindow::answer right after the pool returned (host): rows [tb, tb + n) x K of `ymiss`, with the
    /// doorbell's ids and weights. Sums queue until the layer's flush (or write now if no device stages).
    void host_rows(std::int64_t layer, std::int32_t tb, std::int32_t n, const float* ymiss, const std::int32_t* ids,
                   const float* w, std::int64_t N, std::int64_t K);

    /// Launch the device row sums (contrib_sums kernel) on `cs` into the staging. No sync, no record yet.
    void launch_hits(std::int64_t layer, std::int32_t tb, std::int32_t n, const float* hits, std::int64_t N,
                     std::int64_t K, gpu::Stream cs);
    void launch_bo(std::int64_t layer, std::int32_t tb, std::int32_t n, const float* bo, std::int64_t N,
                   gpu::Stream cs);
    void launch_attn(std::int64_t layer, std::int32_t tb, std::int32_t n, const float* attn, std::int64_t width,
                     gpu::Stream cs);

    /// Sync `cs` once (the sums have landed), drain the queued HOST rows, read the staging, append every record.
    /// The records' layer is the last launch_* call's (a layer's launches all precede its flush).
    void flush(gpu::Stream cs);

  private:
    ContribTrace() = default;
    void drain_locked();

    std::mutex mu_;
    std::FILE* f_ = nullptr;
    bool on_ = false;
    bool device_ok_ = false;
    bool alloc_failed_ = false;
    std::uint32_t win_ = 0;
    std::uint32_t pos_ = 0;
    std::vector<ContribRecord> pend_;
    float *h_hits_ = nullptr, *m_hits_ = nullptr;   ///< mapped sums, rows [max_t * k]
    float *h_bo_ = nullptr, *m_bo_ = nullptr;       ///< mapped sums, rows [max_t]
    float *h_attn_ = nullptr, *m_attn_ = nullptr;   ///< mapped sums, rows [max_t]
    std::int64_t cap_rows_ = 0, cap_tok_ = 0;
    std::int64_t K_ = 0;
    std::int64_t cur_layer_ = -1;   // the last launch_* call's layer, taken by flush
    // the last launch per stage (a layer's flush reads exactly what that layer's launches wrote):
    std::int32_t tb_hits_ = 0, n_hits_ = 0, tb_bo_ = 0, n_bo_ = 0, tb_attn_ = 0, n_attn_ = 0;
};

}  // namespace core
}  // namespace strata
