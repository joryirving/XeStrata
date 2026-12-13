// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Resolve DFlash2 block-attention mode independently of the device backend.
// Upstream Strata 61c21fece (PR #7810); the geometry name is decided here from the pack's head family
// (XESTRATA_DF2_ATTN_MODE=causal|noncausal overrides either way).
#pragma once

#include <string_view>

namespace strata::core {

inline constexpr bool dflash2_causal_attention(std::string_view mode, std::string_view geometry) {
    if (mode == "causal") return true;
    if (mode == "noncausal") return false;
    return geometry == "q4_lite";
}

}  // namespace strata::core
