// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Copyright 2026 MistVVK and XeStrata contributors
// contrib_trace.hpp: the file, the staging, the sums.  Everything is dead weight unless
// XESTRATA_CONTRIB_DUMP names a file; the engine's serving path pays one bool.
#include "strata/core/contrib_trace.hpp"

#include "strata/core/gpu.hpp"
#include "strata/kernels/contrib_sums.hpp"
#include "strata/platform/env.hpp"

#include <cstdlib>
#include <cstring>

namespace strata::core {

namespace {

bool mapped_alloc(std::size_t bytes, void** h, void** d) {
    if (!strata::gpu::alloc_host(h, bytes)) return false;
    std::memset(*h, 0, bytes);
    return strata::gpu::device_pointer(d, *h);
}

// the same fold the device kernel runs: lanes of 128 at a fixed stride, halves folded in a fixed order.
// (Only a host convenience: a device sum vs a host sum of the same row may differ by fold form; each side
// is compared across runs against itself.)
double host_row_sum(const float* row, std::int64_t N) {
    double acc = 0.0;
    for (std::int64_t i = 0; i < N; ++i) acc += static_cast<double>(row[i]);
    return acc;
}

}  // namespace

ContribTrace& ContribTrace::instance() {
    static ContribTrace t;
    return t;
}

void ContribTrace::init() {
    const char* path = strata::env_get("CONTRIB_DUMP");
    if (path == nullptr || *path == '\0') return;
    f_ = std::fopen(path, "wb");
    if (f_ == nullptr) return;
    on_ = true;
    const char* e = strata::env_get("VERIFY_EAGER");
    device_ok_ = e != nullptr && e[0] == '1';
    std::fprintf(stderr, "xestrata contrib dump: %s (%s)\n", path,
                 device_ok_ ? "eager: device stages on" : "captured: HOST rows only");
    std::fflush(stderr);
}

bool ContribTrace::ensure(std::int64_t max_t, std::int64_t k) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!on_ || alloc_failed_) return !alloc_failed_;
    if (cap_rows_ >= max_t * k && cap_tok_ >= max_t) return true;
    const std::int64_t rows = max_t * k, tok = max_t;
    if (h_hits_ != nullptr) {   // first sizing only in practice (max_t is fixed); a resize leaks the old pair
        return false;           // (diagnostic path; the engine keeps going with the trace off)
    }
    if (!mapped_alloc(sizeof(float) * static_cast<std::size_t>(rows), (void**) &h_hits_, (void**) &m_hits_) ||
        !mapped_alloc(sizeof(float) * static_cast<std::size_t>(tok), (void**) &h_bo_, (void**) &m_bo_) ||
        !mapped_alloc(sizeof(float) * static_cast<std::size_t>(tok), (void**) &h_attn_, (void**) &m_attn_)) {
        alloc_failed_ = true;
        return false;
    }
    cap_rows_ = rows;
    cap_tok_ = tok;
    K_ = k;
    return true;
}

void ContribTrace::note_window(std::uint32_t pos) {
    if (!on_) return;
    std::lock_guard<std::mutex> lk(mu_);
    ++win_;
    pos_ = pos;
}

void ContribTrace::host_rows(std::int64_t layer, std::int32_t tb, std::int32_t n, const float* ymiss,
                             const std::int32_t* ids, const float* w, std::int64_t N, std::int64_t K) {
    if (!on_) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (std::int32_t t = 0; t < n; ++t)
        for (std::int64_t j = 0; j < K; ++j) {
            const std::int64_t row = (std::int64_t) tb * K + (std::int64_t) t * K + j;
            ContribRecord r;
            r.win = win_;
            r.pos = pos_;
            r.layer = (std::int32_t) layer;
            r.stage = 1;
            r.t = tb + t;
            r.expert = ids != nullptr ? ids[row] : -1;
            r.weight = w != nullptr ? w[row] : 0.0f;
            r.sum = host_row_sum(ymiss + row * N, N);
            pend_.push_back(r);
        }
    if (!device_ok_) drain_locked();   // captured mode: nothing to wait for, write now
}

void ContribTrace::launch_hits(std::int64_t layer, std::int32_t tb, std::int32_t n, const float* hits,
                               std::int64_t N, std::int64_t K, gpu::Stream cs) {
    if (!on_ || !device_ok_) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (alloc_failed_ || m_hits_ == nullptr || (std::int64_t) tb * K + (std::int64_t) n * K > cap_rows_) return;
    (void) layer;
    cur_layer_ = layer;
    tb_hits_ = tb;
    n_hits_ = n;
    strata::kernels::contrib_row_sums(hits, m_hits_, (std::int64_t) n * K, N, N, cs);
}

void ContribTrace::launch_bo(std::int64_t layer, std::int32_t tb, std::int32_t n, const float* bo, std::int64_t N,
                             gpu::Stream cs) {
    if (!on_ || !device_ok_) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (alloc_failed_ || m_bo_ == nullptr || (std::int64_t) tb + n > cap_tok_) return;
    (void) layer;
    cur_layer_ = layer;
    tb_bo_ = tb;
    n_bo_ = n;
    strata::kernels::contrib_row_sums(bo, m_bo_, (std::int64_t) n, N, N, cs);
}

void ContribTrace::launch_attn(std::int64_t layer, std::int32_t tb, std::int32_t n, const float* attn,
                               std::int64_t width, gpu::Stream cs) {
    if (!on_ || !device_ok_) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (alloc_failed_ || m_attn_ == nullptr || (std::int64_t) tb + n > cap_tok_) return;
    (void) layer;
    cur_layer_ = layer;
    tb_attn_ = tb;
    n_attn_ = n;
    strata::kernels::contrib_row_sums(attn, m_attn_, (std::int64_t) n, width, width, cs);
}

void ContribTrace::flush(gpu::Stream cs) {
    if (!on_) return;
    if (!device_ok_) {
        std::lock_guard<std::mutex> lk(mu_);
        drain_locked();
        return;
    }
    if (!strata::gpu::stream_sync(cs)) return;   // diagnostics never fail a request
    std::lock_guard<std::mutex> lk(mu_);
    if (alloc_failed_ || m_hits_ == nullptr) return;
    const std::int32_t K = (std::int32_t) K_;
    const std::int32_t layer = (std::int32_t) cur_layer_;
    for (std::int32_t r = 0; r < n_hits_ * K; ++r) {   // staging row r = slot row (tb_hits_ * K + r)
        ContribRecord x;
        x.win = win_;
        x.pos = pos_;
        x.layer = (std::int32_t) layer;
        x.stage = 2;
        x.t = tb_hits_ + r / (K > 0 ? K : 1);
        x.expert = r % (K > 0 ? K : 1);   // the route slot j, not an expert id
        x.sum = h_hits_[r];
        pend_.push_back(x);
    }
    for (std::int32_t r = 0; r < n_bo_; ++r) {
        ContribRecord x;
        x.win = win_;
        x.pos = pos_;
        x.layer = (std::int32_t) layer;
        x.stage = 3;
        x.t = tb_bo_ + r;
        x.sum = h_bo_[r];
        pend_.push_back(x);
    }
    for (std::int32_t r = 0; r < n_attn_; ++r) {
        ContribRecord x;
        x.win = win_;
        x.pos = pos_;
        x.layer = (std::int32_t) layer;
        x.stage = 4;
        x.t = tb_attn_ + r;
        x.sum = h_attn_[r];
        pend_.push_back(x);
    }
    tb_hits_ = n_hits_ = tb_bo_ = n_bo_ = tb_attn_ = n_attn_ = 0;   // the staging is single-slot per stage
    drain_locked();
}

void ContribTrace::drain_locked() {
    if (f_ == nullptr || pend_.empty()) return;
    std::fwrite(pend_.data(), sizeof(ContribRecord), pend_.size(), f_);
    std::fflush(f_);
    pend_.clear();
}

}  // namespace strata::core
