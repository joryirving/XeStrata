// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Copyright 2026 MistVVK and XeStrata contributors
// contrib_trace.hpp: the file, the staging, the sums.  Everything is dead weight unless
// XESTRATA_CONTRIB_DUMP names a file; the engine's serving path pays one bool.
#include "strata/core/contrib_trace.hpp"

#include "strata/core/gpu.hpp"
#include "strata/kernels/elementwise.hpp"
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

// the host's own ordered row sum (a plain double accumulator, every component in order)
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
    if (s_[2].h != nullptr) return false;   // first sizing only in practice (max_t is fixed)
    const std::int64_t rows = max_t * k, tok = max_t;
    if (!mapped_alloc(sizeof(float) * static_cast<std::size_t>(rows), (void**) &s_[2].h, (void**) &s_[2].m) ||
        !mapped_alloc(sizeof(float) * static_cast<std::size_t>(rows), (void**) &s_[11].h, (void**) &s_[11].m) ||
        !mapped_alloc(sizeof(float) * static_cast<std::size_t>(tok), (void**) &s_[3].h, (void**) &s_[3].m) ||
        !mapped_alloc(sizeof(float) * static_cast<std::size_t>(tok), (void**) &s_[4].h, (void**) &s_[4].m) ||
        !mapped_alloc(sizeof(float) * static_cast<std::size_t>(tok), (void**) &s_[5].h, (void**) &s_[5].m) ||
        !mapped_alloc(sizeof(float) * static_cast<std::size_t>(tok), (void**) &s_[6].h, (void**) &s_[6].m) ||
        !mapped_alloc(sizeof(float) * static_cast<std::size_t>(tok), (void**) &s_[7].h, (void**) &s_[7].m) ||
        !mapped_alloc(sizeof(float) * static_cast<std::size_t>(tok), (void**) &s_[8].h, (void**) &s_[8].m) ||
        !mapped_alloc(sizeof(float) * static_cast<std::size_t>(tok), (void**) &s_[9].h, (void**) &s_[9].m) ||
        !mapped_alloc(sizeof(float) * static_cast<std::size_t>(tok), (void**) &s_[12].h, (void**) &s_[12].m)) {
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

void ContribTrace::host_plan(std::int64_t layer, int grp, const std::int32_t* counts) {
    if (!on_) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (std::int32_t j = 0; j < 4; ++j) {
        ContribRecord r;
        r.win = win_;
        r.pos = pos_;
        r.layer = (std::int32_t) layer;
        r.stage = 10;
        r.t = 0;   // PLAN is per (window, layer, group); the group rides as the weight
        r.expert = j;
        r.weight = static_cast<float>(grp);
        r.sum = counts != nullptr ? static_cast<double>(counts[j]) : 0.0;
        pend_.push_back(r);
    }
    if (!device_ok_) drain_locked();
}

void ContribTrace::launch(std::int32_t stage, std::int64_t layer, std::int32_t tb, std::int32_t n, const float* p,
                          std::int64_t width, gpu::Stream cs) {
    if (!on_ || !device_ok_) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (alloc_failed_ || stage < 2 || stage > 12) return;
    Slot& s = s_[stage];
    if (s.h == nullptr) return;
    const bool wide = stage == 2 || stage == 11;   // K rows per token
    const std::int64_t rows = wide ? (std::int64_t) n * K_ : (std::int64_t) n;
    const std::int64_t base = wide ? (std::int64_t) tb * K_ : (std::int64_t) tb;
    if (base + rows > (wide ? cap_rows_ : cap_tok_)) return;
    s.tb = tb;
    s.n = n;
    s.layer = layer;
    s.k = wide ? (std::int32_t) K_ : 0;
    strata::kernels::contrib_row_sums(p, s.m, rows, width, width, cs);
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
    for (std::int32_t stage = 2; stage <= 12; ++stage) {
        Slot& s = s_[stage];
        if (s.n <= 0) continue;
        const std::int32_t K = s.k > 0 ? s.k : 1;
        const std::int64_t rows = s.k > 0 ? (std::int64_t) s.n * K : (std::int64_t) s.n;
        for (std::int64_t r = 0; r < rows; ++r) {
            ContribRecord x;
            x.win = win_;
            x.pos = pos_;
            x.layer = (std::int32_t) s.layer;
            x.stage = stage;
            x.t = s.tb + (s.k > 0 ? (std::int32_t)(r / K) : (std::int32_t) r);
            x.expert = s.k > 0 ? (std::int32_t)(r % K) : -1;   // HITS/PARTS: the route slot j
            x.sum = s.h[r];
            pend_.push_back(x);
        }
        s.tb = s.n = 0;
        s.layer = -1;
    }
    drain_locked();
}

void ContribTrace::drain_locked() {
    if (f_ == nullptr || pend_.empty()) return;
    std::fwrite(pend_.data(), sizeof(ContribRecord), pend_.size(), f_);
    std::fflush(f_);
    pend_.clear();
}

}  // namespace strata::core
