// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Copyright 2026 MistVVK and XeStrata contributors
// contrib_sums.hpp's kernel (XESTRATA_CONTRIB_DUMP diagnostics).  Determinism, not speed: a
// row's sum folds lane partials in an explicit halving order (a specified order, not a
// group-primitive's), so two replays of the same row bits give the same sum bits - a
// difference is a changed row, never a new order.  The store to mapped host memory waits the
// group with a release fence, like the doorbell's ring (elementwise.cpp's bump_host).
#include "strata/kernels/contrib_sums.hpp"

#include "strata/core/runtime.hpp"

#include <sycl/sycl.hpp>

namespace strata::kernels {

namespace {
struct ContribRowSumsKernel;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

constexpr int kLanes = 128;
}  // namespace

void contrib_row_sums(const float* src, float* dst, int64_t rows, int64_t N, int64_t ld, void* stream) {
    if (rows <= 0 || N <= 0) return;
    const int n = (int) N;
    const int64_t ldw = (int64_t) ld;
    queue_for(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(kLanes), h);
        h.parallel_for<ContribRowSumsKernel>(
            sycl::nd_range<1>((size_t) rows * kLanes, kLanes), [=](sycl::nd_item<1> it) {
                const int64_t row = (int64_t) it.get_group(0);
                const int lane = (int) it.get_local_id(0);
                const float* r = src + row * ldw;
                float acc = 0.0f;
                for (int i = lane; i < n; i += kLanes) acc += r[i];
                part[lane] = acc;
                sycl::group_barrier(it.get_group());
                for (int off = kLanes / 2; off > 0; off >>= 1) {
                    if (lane < off) part[lane] += part[lane + off];
                    sycl::group_barrier(it.get_group());
                }
                if (lane == 0) {
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                    reinterpret_cast<volatile float*>(dst)[row] = part[0];
                }
            });
    });
}

}  // namespace strata::kernels
