#pragma once

// C-layout result for the qualification-only shared probe. A successful call
// reports diagnostics; exact/eos are independent gates, not a speed claim.
struct crispasr_spec_external_result {
    int exact, eos, usable, tokens, draft_tokens, forwards, proposed, accepted, corrections;
    double encoder_ms, tokenize_ms, prefill_ms, greedy_ms, replay_ms, replay_prefill_ms;
};
