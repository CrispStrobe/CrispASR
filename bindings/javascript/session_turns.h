#pragma once
#include "crispasr.h"
#include "session_tasks.h"
#include <stdexcept>
#include <string>
#include <vector>
#include <emscripten/bind.h>

// Turn-taking for voice agents: crispasr_turns_* as a class. Events are
// {type, time, at, probability, byTimeout}, with the type names of Python.
class BindingTurnDetector {
    crispasr_turns* handle = nullptr;
    crispasr_turns* open() const {
        binding_check_reentry();
        if (!handle)
            throw std::runtime_error("turn detector is closed");
        return handle;
    }

public:
    BindingTurnDetector(const std::string& model, int threads) {
        binding_check_reentry();
        handle = crispasr_turns_open(model.c_str(), threads);
        if (!handle)
            throw std::runtime_error("turn-taking model could not open");
    }
    BindingTurnDetector(const BindingTurnDetector&) = delete;
    BindingTurnDetector& operator=(const BindingTurnDetector&) = delete;
    ~BindingTurnDetector() { crispasr_turns_free(handle); }

    void set_option(const std::string& name, double value) {
        if (crispasr_turns_set_option(open(), name.c_str(), value) != 0)
            throw std::invalid_argument("no such option: " + name);
    }
    // `agent` is what the agent is playing, or null while it is silent.
    emscripten::val push(const emscripten::val& user, const emscripten::val& agent) {
        static const char* const names[] = {"speech_start",     "speech_end",  "end_of_turn", "barge_in",
                                            "user_backchannel", "backchannel", "filler",      "user_laugh",
                                            "raised_voice",     "whisper",     "filled_pause"};
        crispasr_turns* t = open();
        const std::vector<float> u = binding_pcm(user), a = binding_pcm(agent, true);
        if (!a.empty() && a.size() != u.size())
            throw std::invalid_argument("user and agent need the same number of samples");
        if (crispasr_turns_push(t, u.data(), a.empty() ? nullptr : a.data(), (int)u.size()) < 0)
            throw std::runtime_error("turn detection failed");
        auto events = emscripten::val::array();
        crispasr_turn_event e;
        for (int i = 0; crispasr_turns_next(t, &e) == 1; i++) {
            auto o = emscripten::val::object();
            o.set("type", std::string(names[e.type - 1]));
            o.set("time", e.time_s);
            o.set("at", e.at_s);
            o.set("probability", e.probability);
            o.set("byTimeout", e.by_timeout != 0);
            events.set(i, o);
        }
        return events;
    }
    emscripten::val probabilities() const {
        crispasr_turn_probs p{};
        crispasr_turns_get_probs(open(), &p);
        auto o = emscripten::val::object();
        o.set("vad", p.vad);
        o.set("eot", p.eot);
        o.set("backchannel", p.backchannel);
        o.set("barge_in", p.barge_in);
        o.set("user_laugh", p.user_laugh);
        o.set("raised_voice", p.raised_voice);
        o.set("whisper", p.whisper);
        o.set("filled_pause", p.filled_pause);
        return o;
    }
    // null: decide by the level of the agent's audio
    void set_agent_speaking(const emscripten::val& speaking) {
        const bool unknown = speaking.isNull() || speaking.isUndefined();
        crispasr_turns_set_agent_speaking(open(), unknown ? -1 : speaking.as<bool>());
    }
    bool turn_open() const { return crispasr_turns_turn_open(open()) != 0; }
    void close_turn() { crispasr_turns_close_turn(open()); }
    void reset() { crispasr_turns_reset(open()); }
    void close() {
        binding_check_reentry();
        crispasr_turns_free(handle);
        handle = nullptr;
    }
};
static void binding_register_turns() {
    emscripten::class_<BindingTurnDetector>("TurnDetector")
        .constructor<const std::string&, int>()
        .function("setOption", &BindingTurnDetector::set_option)
        .function("push", &BindingTurnDetector::push)
        .function("probabilities", &BindingTurnDetector::probabilities)
        .function("setAgentSpeaking", &BindingTurnDetector::set_agent_speaking)
        .function("turnOpen", &BindingTurnDetector::turn_open)
        .function("closeTurn", &BindingTurnDetector::close_turn)
        .function("reset", &BindingTurnDetector::reset)
        .function("close", &BindingTurnDetector::close);
}
