#pragma once

#include <string_view>

namespace voxcpm2_weights {

// Each of these explicit fallback modes calls an eager transformer kernel.
inline bool can_drop_blocks(bool use_graph, bool legacy_prefill, bool fa_cpu) {
    return use_graph && !legacy_prefill && !fa_cpu;
}

// Only these transformer blocks can live exclusively on a discrete GPU.
// RALM prefill runs on the host. Even the graph VAE encoder first reads
// vae.enc.blk.* on the CPU to reconstruct weight-normalized convolutions
// and upload alpha and bias values (#661). Keep unknown families readable.
inline bool keep_on_host(const char* name, void*) {
    const std::string_view tensor(name);
    const auto starts_with = [tensor](std::string_view prefix) { return tensor.substr(0, prefix.size()) == prefix; };
    return !starts_with("tslm.blk.") && !starts_with("locenc.blk.") && !starts_with("locdit.blk.");
}

} // namespace voxcpm2_weights
