// SPDX-License-Identifier: MIT
#pragma once

#include "spec_decode.h"
#include <utility>

namespace core_spec_decode {
// Model-free batching contract. A native backend must independently bind
// each lane to its own prompt/KV/mask and overwrite from request.past. This
// does not allocate or share any real cache, and is not a production path.
struct BatchLane {
    int32_t first, eos;
    size_t prompt, limit, k;
    Tokens draft;
};
struct BatchRequest {
    size_t lane, past;
    Tokens ids;
};
struct BatchReply {
    size_t lane;
    bool ok;
    Tokens predictions;
};
enum class LaneStatus { active, complete, failed, cancelled };
struct BatchResult {
    Tokens tokens;
    Stats stats;
    LaneStatus status = LaneStatus::active;
    bool reset_required = false;
};
struct NeverCancel {
    bool operator()(size_t) const { return false; }
};

// Verify receives only active lanes. It may return replies in any order,
// but exactly one reply per request with the given lane ID is mandatory.
// A false batch result or malformed routing invalidates every in-flight
// lane; an explicit lane-level failure invalidates only that lane. No partial
// tokens/stats escape for failed or cancelled lanes. Completed results are
// not reissued; the caller owns physical KV lifetime and any retry prefill.
template <class Verify, class Cancel = NeverCancel>
std::vector<BatchResult> run_batch(const std::vector<BatchLane>& lanes, Verify verify, Cancel cancel = {}) {
    std::vector<BatchResult> results(lanes.size());
    std::vector<Cursor> cursors(lanes.size());
    auto invalidate = [&](size_t i, LaneStatus why) {
        results[i] = {};
        results[i].status = why;
        // Safe even if the request was cancelled before its first replay.
        results[i].reset_required = true;
    };
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        auto& result = results[i];
        if (!lane.k || lane.limit > std::numeric_limits<size_t>::max() - lane.prompt) {
            invalidate(i, LaneStatus::failed);
        } else if (cancel(i)) {
            invalidate(i, LaneStatus::cancelled);
        } else if (!lane.limit || lane.first == lane.eos) {
            result.stats.eos = lane.limit && lane.first == lane.eos;
            result.status = LaneStatus::complete;
        } else {
            result.tokens.push_back(lane.first);
            cursors[i] = initial_cursor(lane.first, lane.draft);
            if (lane.limit == 1)
                result.status = LaneStatus::complete;
        }
    }
    for (;;) {
        std::vector<BatchRequest> requests;
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& result = results[i];
            const auto& lane = lanes[i];
            if (result.status != LaneStatus::active)
                continue;
            if (cancel(i)) {
                invalidate(i, LaneStatus::cancelled);
                continue;
            }
            BatchRequest req{i, lane.prompt + result.tokens.size() - 1, {}};
            prepare_rows(result.tokens, lane.draft, lane.limit, lane.k, cursors[i], req.ids);
            requests.push_back(std::move(req));
        }
        if (requests.empty())
            break;
        std::vector<BatchReply> replies;
        bool routed = verify(requests, replies) && replies.size() == requests.size();
        std::vector<const BatchReply*> by_lane(lanes.size(), nullptr);
        std::vector<bool> pending(lanes.size(), false);
        for (const auto& req : requests)
            pending[req.lane] = true;
        if (routed)
            for (const auto& reply : replies) {
                if (reply.lane >= lanes.size() || !pending[reply.lane] || by_lane[reply.lane]) {
                    routed = false;
                    break;
                }
                by_lane[reply.lane] = &reply;
            }
        for (const auto& req : requests) {
            const auto i = req.lane;
            const auto& lane = lanes[i];
            auto& result = results[i];
            if (cancel(i)) {
                invalidate(i, LaneStatus::cancelled);
                continue;
            }
            IgnoreToken ignore;
            if (!routed || !by_lane[i] || !by_lane[i]->ok ||
                !commit_rows(lane.eos, lane.draft, req.ids, by_lane[i]->predictions, cursors[i], result.tokens,
                             result.stats, ignore)) {
                invalidate(i, LaneStatus::failed);
            } else if (result.stats.eos || result.tokens.size() == lane.limit) {
                result.status = LaneStatus::complete;
            }
        }
    }
    return results;
}
} // namespace core_spec_decode
