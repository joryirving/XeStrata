// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Visibility of a key in the speculative block (context masking is separate).
// Upstream Strata 61c21fece (PR #7810).
#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_DF2_MASK_HD __host__ __device__
#else
#define STRATA_DF2_MASK_HD
#endif
namespace strata::kernels {
STRATA_DF2_MASK_HD constexpr bool df2_block_key_visible(bool causal, int query_row, int key_row) {
    return !causal || key_row <= query_row;
}
}  // namespace strata::kernels
#undef STRATA_DF2_MASK_HD
