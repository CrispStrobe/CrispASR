// crispasr_turns.cpp — crispasr_turns_*: turn-taking for voice agents from two
// live audio channels. See include/crispasr.h.

#include "crispasr.h"

#include "crispasr_vad.h" // crispasr_euphon_model
#include "euphon_turns.h"
#include "euphon_vadr.h"

#include <algorithm>
#include <deque>
#include <memory>
#include <vector>

struct crispasr_turns {
    std::shared_ptr<euphon_vadr_model> model; // outlives the stream
    std::unique_ptr<euphon_vadr_stream, void (*)(euphon_vadr_stream*)> stream{nullptr, euphon_vadr_stream_free};
    int n_threads = 1;
    euphon_turns rules;
    std::deque<crispasr_turn_event> events;
    std::vector<float> user, agent; // less than a frame, left from the last push
    crispasr_turn_probs probs{};
    int agent_speaking = -1; // as the application says; -1: by the level of its audio
    int agent_hang = 0;      // frames for which the agent still counts as speaking
};

extern "C" {

CRISPASR_API struct crispasr_turns* crispasr_turns_open(const char* model_path, int n_threads) {
    if (!model_path || !*model_path)
        return nullptr;
    auto t = std::make_unique<crispasr_turns>();
    t->model = crispasr_euphon_model(model_path);
    t->stream.reset(euphon_vadr_stream_new(t->model.get(), /*with_agent=*/1));
    if (!t->stream)
        return nullptr;
    t->n_threads = std::max(1, n_threads);
    t->rules.config.apply(euphon_vadr_get_thresholds(t->model.get()));
    return t.release();
}

CRISPASR_API void crispasr_turns_free(struct crispasr_turns* t) {
    delete t;
}

CRISPASR_API void crispasr_turns_reset(struct crispasr_turns* t) {
    if (!t)
        return;
    euphon_vadr_stream_reset(t->stream.get());
    t->rules.reset();
    t->events.clear();
    t->user.clear();
    t->agent.clear();
    t->probs = {};
    t->agent_speaking = -1;
    t->agent_hang = 0;
}

CRISPASR_API int crispasr_turns_set_option(struct crispasr_turns* t, const char* name, double value) {
    return t && name && t->rules.config.set(name, value) ? 0 : -1;
}

CRISPASR_API int crispasr_turns_push(struct crispasr_turns* t, const float* user, const float* agent, int n_samples) {
    if (!t || n_samples < 0 || (n_samples > 0 && !user))
        return -1;
    t->user.insert(t->user.end(), user, user + n_samples);
    if (agent)
        t->agent.insert(t->agent.end(), agent, agent + n_samples);
    else
        t->agent.resize(t->user.size(), 0.0f);

    constexpr size_t kHop = EUPHON_VADR_HOP;
    const size_t n = t->user.size() / kHop;
    std::vector<euphon_vadr_frame> frames(n);
    const int rc =
        euphon_vadr_stream_push(t->stream.get(), t->user.data(), t->agent.data(), (int)n, t->n_threads, frames.data());
    if (rc == 0) {
        for (size_t i = 0; i < n; i++) {
            double power = 0;
            for (size_t k = i * kHop; k < (i + 1) * kHop; k++)
                power += (double)t->agent[k] * t->agent[k];
            t->agent_hang = power / kHop > 1e-5 ? 10 : std::max(0, t->agent_hang - 1); // -50 dB, 200 ms
            t->rules.step(frames[i], t->agent_speaking < 0 ? t->agent_hang > 0 : t->agent_speaking != 0, t->events);
        }
        if (n) {
            const euphon_vadr_frame& f = frames.back();
            t->probs = {f.vad,        f.eot,          f.backchannel, f.barge_in,
                        f.user_laugh, f.raised_voice, f.whisper,     f.filled_pause};
        }
    }
    t->user.erase(t->user.begin(), t->user.begin() + (std::ptrdiff_t)(n * kHop));
    t->agent.erase(t->agent.begin(), t->agent.begin() + (std::ptrdiff_t)(n * kHop));
    return rc == 0 ? (int)t->events.size() : -2;
}

CRISPASR_API int crispasr_turns_next(struct crispasr_turns* t, struct crispasr_turn_event* out) {
    if (!t || !out)
        return -1;
    if (t->events.empty())
        return 0;
    *out = t->events.front();
    t->events.pop_front();
    return 1;
}

CRISPASR_API int crispasr_turns_get_probs(const struct crispasr_turns* t, struct crispasr_turn_probs* out) {
    if (!t || !out)
        return -1;
    *out = t->probs;
    return 0;
}

CRISPASR_API void crispasr_turns_set_agent_speaking(struct crispasr_turns* t, int speaking) {
    if (t)
        t->agent_speaking = speaking < 0 ? -1 : speaking != 0;
}

CRISPASR_API int crispasr_turns_turn_open(const struct crispasr_turns* t) {
    return t && t->rules.turn_open();
}

CRISPASR_API void crispasr_turns_close_turn(struct crispasr_turns* t) {
    if (t)
        t->rules.close();
}

} // extern "C"
