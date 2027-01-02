#include "tdt-native-search.h"
#include "core/tinyasr_tdt_ko.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <tuple>

namespace {
using namespace core_tinyasr;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template <class T> T read(std::istream& source) {
    T value{};
    require(bool(source >> value), "invalid or missing TDT trace value");
    return value;
}

ggml_tensor* indices(ggml_context* ctx, const int32_t* ids, size_t count) {
    auto* tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
    std::memcpy(tensor->data, ids, ggml_nbytes(tensor));
    return tensor;
}

void compute(ggml_context* ctx, std::initializer_list<ggml_tensor*> outputs) {
    auto* graph = ggml_new_graph(ctx);
    for (auto* tensor : outputs)
        ggml_build_forward_expand(graph, tensor);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS, "native TDT graph compute failed");
}

struct PredictorState {
    std::array<float, tdt_width> hidden{}, cell{}, projected{};
};

class NativeScorer {
public:
    NativeScorer(ggml_context* storage, ggml_tensor* frames, const FindWeight& find, const std::vector<int32_t>& ids,
                 bool korean)
        : korean_(korean), find_(find), ctx_(ggml_init({8 * 1024 * 1024, nullptr, false}), ggml_free) {
        require(ctx_ != nullptr, "could not allocate native TDT graph arena");
        joiner_ = prepare_tdt_joiner(storage, frames, indices(storage, ids.data(), ids.size()), find);
        compute(storage, {joiner_.encoder, joiner_.tokens, joiner_.token_bias});
        // Keep only materialized inputs in the reusable per-score graph.
        for (auto** input : {&joiner_.encoder, &joiner_.tokens, &joiner_.token_bias}) {
            auto* data = ggml_dup_tensor(storage, *input);
            std::memcpy(data->data, (*input)->data, ggml_nbytes(data));
            *input = data;
        }
    }

    TdtScores score(size_t frame, const std::vector<TdtToken>& history) {
        auto* ctx = ctx_.get();
        ggml_reset(ctx);
        std::vector<int32_t> prefix;
        prefix.reserve(history.size());
        for (const auto& tok : history)
            prefix.push_back(tok.id);
        auto found = cache_.find(prefix);
        if (found == cache_.end() && korean_) {
            const auto context = ko_tdt_context(prefix);
            const auto predictor = build_ko_tdt_predictor(ctx, indices(ctx, context.data(), context.size()), find_);
            compute(ctx, {predictor.projected});
            found = cache_.try_emplace(std::move(prefix)).first;
            auto& projection = found->second.projected;
            std::memcpy(projection.data(), predictor.projected->data, sizeof(projection));
            ggml_reset(ctx);
        } else if (found == cache_.end()) {
            const int32_t next = prefix.empty() ? 0 : prefix.back();
            const std::array<int32_t, 2> context = {prefix.size() < 2 ? 0 : prefix[prefix.size() - 2], next};
            const PredictorState* previous = &initial_;
            if (!prefix.empty()) {
                prefix.pop_back();
                const auto parent = cache_.find(prefix);
                require(parent != cache_.end(), "TDT scored a prefix before its parent");
                previous = &parent->second;
                prefix.push_back(next);
            }
            const auto predictor =
                build_tdt_predictor(ctx, indices(ctx, &next, 1), indices(ctx, context.data(), context.size()),
                                    activation(previous->hidden.data()), activation(previous->cell.data()), find_);
            compute(ctx, {predictor.hidden, predictor.cell, predictor.projected});
            found = cache_.try_emplace(std::move(prefix)).first;
            auto& state = found->second;
            std::memcpy(state.hidden.data(), predictor.hidden->data, sizeof(state.hidden));
            std::memcpy(state.cell.data(), predictor.cell->data, sizeof(state.cell));
            std::memcpy(state.projected.data(), predictor.projected->data, sizeof(state.projected));
            ggml_reset(ctx);
        }
        auto joiner = joiner_;
        require(frame < size_t(joiner.encoder->ne[1]), "native TDT frame outside encoder output");
        joiner.encoder = ggml_view_1d(ctx, joiner.encoder, tdt_width, frame * joiner.encoder->nb[1]);
        const auto logits = build_tdt_logits(ctx, joiner, activation(found->second.projected.data()));
        compute(ctx, {logits[1], logits[2]});
        const auto* token_logits = static_cast<const float*>(logits[1]->data);
        TdtScores result{std::vector<float>(token_logits, token_logits + logits[1]->ne[0]), {}};
        std::memcpy(result.durations.data(), logits[2]->data, sizeof(result.durations));
        return result;
    }

    void clear() { cache_.clear(); }
    size_t prefixes() const { return cache_.size(); }

private:
    ggml_tensor* activation(const float* values) const {
        auto* result = ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_F32, tdt_width);
        std::memcpy(result->data, values, ggml_nbytes(result));
        return result;
    }

    bool korean_;
    FindWeight find_;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_;
    TdtJoiner joiner_{};
    PredictorState initial_;
    std::map<std::vector<int32_t>, PredictorState> cache_;
};

struct LogitStats {
    size_t rows = 0;
    size_t winners = 0;
    float max_abs = 0;
    double min_cos = 1;

    template <class Row>
    void compare(const Row& reference, const Row& native, size_t frame, const char* head,
                 const std::vector<int32_t>* ids = nullptr) {
        double ref_norm = 0, native_norm = 0, dot = 0;
        for (size_t i = 0; i < reference.size(); ++i) {
            const double a = reference[i], b = native[i];
            require(std::isfinite(a) && std::isfinite(b), "nonfinite native or reference TDT logits");
            ref_norm += a * a;
            native_norm += b * b;
            dot += a * b;
            max_abs = std::max(max_abs, std::abs(reference[i] - native[i]));
        }
        if (ref_norm > 0 && native_norm > 0)
            min_cos = std::min(min_cos, dot / std::sqrt(ref_norm * native_norm));
        else if (ref_norm != native_norm)
            min_cos = std::min(min_cos, 0.0);
        const auto a = std::max_element(reference.begin(), reference.end()) - reference.begin();
        const auto b = std::max_element(native.begin(), native.end()) - native.begin();
        ++rows;
        winners += a == b;
        if (a != b && rows - winners == 1) {
            const auto label = [&](size_t i) { return ids ? ids->at(i) : int32_t(i); };
            std::cout << "first_logit_rank_difference head=" << head << " row=" << rows << " frame=" << frame
                      << " reference=" << label(a) << " native=" << label(b)
                      << " reference_gap=" << reference[a] - reference[b] << " native_gap=" << native[b] - native[a]
                      << '\n';
        }
    }

    void report(const char* head) const {
        std::cout << "matched_prefix_logits head=" << head << " winners=" << winners << '/' << rows
                  << " max_abs=" << max_abs << " min_cos=" << min_cos << '\n';
    }
};

auto decision(const TdtTransition& step) {
    return std::tie(step.frame, step.round, step.parent, step.token, step.duration, step.destination);
}

void print_step(const char* kind, const TdtTransition& step) {
    std::cout << ' ' << kind << '=' << step.frame << ',' << step.round << ',' << step.parent << ',' << step.token << ','
              << step.duration << ',' << step.destination;
}

void print_tokens(const char* kind, const std::vector<TdtToken>& tokens) {
    for (const auto& tok : tokens)
        std::cout << kind << ' ' << tok.id << ' ' << tok.frame << ' ' << tok.log_probability << '\n';
}
} // namespace

bool compare_native_search(ggml_context* storage, ggml_tensor* frames, const core_tinyasr::FindWeight& find,
                           const char* trace, bool korean, bool decode_only) {
    std::ifstream input(trace);
    require(read<std::string>(input) == "TDT1", "invalid TDT capture format");
    const auto frame_count = read<size_t>(input);
    const auto beam = read<size_t>(input);
    const auto vocabulary = read<size_t>(input);
    require(frame_count == size_t(frames->ne[1]) && (beam == 1 || beam == 4) &&
                (korean ? vocabulary == tdt_vocabulary : vocabulary > 1 && vocabulary <= 1056) &&
                read<char>(input) == 'I',
            "TDT trace and decoder preset dimensions differ");
    std::vector<int32_t> ids(vocabulary);
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = read<int32_t>(input);
        if (korean)
            require(ids[i] == int32_t(i), "invalid ordered Korean TDT token ID");
        else
            require(ids[i] >= 0 && ids[i] < 1056, "invalid English TDT token ID");
    }
    NativeScorer scorer(storage, frames, find, ids, korean);
    const auto score_native = [&](size_t frame, const auto& prefix) { return scorer.score(frame, prefix); };
    if (decode_only) {
        const auto tokens = tdt_search(frame_count, ids, beam, score_native, [](const auto&) {});
        print_tokens("native_token", tokens);
        return true;
    }
    LogitStats token_stats, duration_stats;
    std::vector<TdtTransition> expected_steps;
    const auto score_reference = [&](size_t frame, const std::vector<TdtToken>& prefix) {
        require(read<char>(input) == 'S' && read<size_t>(input) == frame && read<size_t>(input) == prefix.size(),
                "Rust trace did not follow replay frame or prefix length");
        for (const auto& tok : prefix)
            require(read<int32_t>(input) == tok.id, "Rust trace did not follow replay prefix token");
        TdtScores scores{std::vector<float>(vocabulary), {}};
        for (auto& value : scores.tokens)
            value = read<float>(input);
        for (auto& value : scores.durations)
            value = read<float>(input);
        const auto native = scorer.score(frame, prefix);
        token_stats.compare(scores.tokens, native.tokens, frame, "token", &ids);
        duration_stats.compare(scores.durations, native.durations, frame, "duration");
        return scores;
    };
    const auto observe_reference = [&](const TdtTransition& step) {
        require(read<char>(input) == 'E', "missing Rust transition");
        const TdtTransition expected{read<size_t>(input),  read<size_t>(input),   read<size_t>(input),
                                     read<int32_t>(input), read<unsigned>(input), read<size_t>(input),
                                     read<float>(input),   read<float>(input)};
        require(decision(step) == decision(expected) &&
                    std::abs(step.token_log_probability - expected.token_log_probability) <= 2e-5f &&
                    std::abs(step.score - expected.score) <= 2e-4f,
                "Rust trace did not follow replay transition");
        expected_steps.push_back(expected);
    };
    const auto expected = tdt_search(frame_count, ids, beam, score_reference, observe_reference);
    require(read<char>(input) == 'W' && read<size_t>(input) == expected.size(),
            "missing or different Rust final token count");
    for (const auto& tok : expected)
        require(read<char>(input) == 'W' && read<int32_t>(input) == tok.id && read<size_t>(input) == tok.frame &&
                    std::abs(read<float>(input) - tok.log_probability) <= 2e-5f,
                "Rust trace did not follow replay final token");
    require((input >> std::ws).eof(), "extra data after Rust final tokens");
    token_stats.report("token");
    duration_stats.report("duration");

    scorer.clear();
    size_t steps = 0, matched_steps = 0;
    bool diverged = false;
    float max_logp_delta = 0, max_score_delta = 0;
    const auto observe_native = [&](const TdtTransition& step) {
        const size_t index = steps++;
        if (diverged)
            return;
        if (index >= expected_steps.size() || decision(step) != decision(expected_steps[index])) {
            diverged = true;
            std::cout << "first_transition_difference row=" << steps;
            if (index < expected_steps.size())
                print_step("reference", expected_steps[index]);
            print_step("native", step);
            std::cout << '\n';
            return;
        }
        const auto& ref = expected_steps[index];
        ++matched_steps;
        max_logp_delta = std::max(max_logp_delta, std::abs(step.token_log_probability - ref.token_log_probability));
        max_score_delta = std::max(max_score_delta, std::abs(step.score - ref.score));
    };
    const auto start = std::chrono::steady_clock::now();
    const auto native = tdt_search(frame_count, ids, beam, score_native, observe_native);
    const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
    const auto match = std::mismatch(expected.begin(), expected.end(), native.begin(), native.end(),
                                     [](const auto& a, const auto& b) { return a.id == b.id && a.frame == b.frame; });
    const bool final_match = match.first == expected.end() && match.second == native.end();
    print_tokens("reference_token", expected);
    print_tokens("native_token", native);
    const bool decisions_match = matched_steps == steps && steps == expected_steps.size() && final_match;
    std::cout << "native_search beam=" << beam << " frames=" << frame_count << " prefixes=" << scorer.prefixes()
              << " reference_steps=" << expected_steps.size() << " native_steps=" << steps
              << " common_steps=" << matched_steps << " max_token_logp_delta=" << max_logp_delta
              << " max_score_delta=" << max_score_delta << " final_common=" << match.first - expected.begin()
              << " reference_tokens=" << expected.size() << " native_tokens=" << native.size()
              << " final_match=" << final_match << " decisions_match=" << decisions_match
              << " native_search_ms=" << elapsed.count() << '\n';
    return decisions_match;
}
