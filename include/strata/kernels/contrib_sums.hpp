// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Copyright 2026 MistVVK and XeStrata contributors
// The XESTRATA_CONTRIB_DUMP row sums: one ordered float32 sum per contribution row (see
// strata/core/contrib_trace.hpp).  One work-group per row; each lane adds a fixed stride of
// components and the 128 lane partials fold in a fixed halving order, so two replays of the
// same row bits give the same sum bits - a difference is a changed row, never a new order.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// `rows` sums of `N` floats each: row r of `src` (ld `ld`) summed into mapped host float
/// `dst[r]` (the host reads it after its queue sync).  Launches on `stream` in order.
void contrib_row_sums(const float* src, float* dst, int64_t rows, int64_t N, int64_t ld, void* stream);

}  // namespace strata::kernels
