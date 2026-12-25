// euphon_turns.h — turn-taking events from the frame outputs of Euphon VAD-R.
//
// The rules and their defaults are those of the authors' runtime
// (runtime/euphon_vadr/logic.py in tetiai/euphon-vad-r, Apache-2.0, Copyright
// 2026 TetiAI S.R.L.). The C API in crispasr_turns.cpp runs them on audio.

#pragma once

#include "crispasr.h"
#include "euphon_vadr.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <string>

struct euphon_turns_config {
    double vad_on = 0.5, vad_off = 0.35;
    double vad_min_on_ms = 60, vad_min_off_ms = 160;
    double eot_threshold = 0.5; // this and the next one: see apply()
    double eot_min_silence_ms = 100;
    double eot_max_silence_ms = 1500; // ends the turn whatever the model says
    double barge_threshold = 0.5, barge_min_ms = 200;
    double bc_threshold = 0.5;
    double bc_min_gap_s = 2.5; // between two reactions of the agent
    double bc_after_s = 2.0;   // none this early in a turn
    double bc_max_eot = 0.57;  // none when the turn is about to end
    double bc_in_pauses = 0;   // 1: only while the user pauses
    double filler_after_ms = 700;
    double para_threshold = 0.5, para_min_ms = 100;

    // The decision thresholds stored in the model file.
    void apply(const euphon_vadr_thresholds& t) {
        eot_threshold = t.eot_threshold;
        eot_min_silence_ms = t.eot_min_silence_ms;
        barge_threshold = t.barge_threshold;
        bc_threshold = t.bc_threshold;
    }

    // False if there is no option of this name.
    bool set(const std::string& name, double value) {
        const struct {
            const char* name;
            double* value;
        } options[] = {
            {"vad_on", &vad_on},
            {"vad_off", &vad_off},
            {"vad_min_on_ms", &vad_min_on_ms},
            {"vad_min_off_ms", &vad_min_off_ms},
            {"eot_threshold", &eot_threshold},
            {"eot_min_silence_ms", &eot_min_silence_ms},
            {"eot_max_silence_ms", &eot_max_silence_ms},
            {"barge_threshold", &barge_threshold},
            {"barge_min_ms", &barge_min_ms},
            {"bc_threshold", &bc_threshold},
            {"bc_min_gap_s", &bc_min_gap_s},
            {"bc_after_s", &bc_after_s},
            {"bc_max_eot", &bc_max_eot},
            {"bc_in_pauses", &bc_in_pauses},
            {"filler_after_ms", &filler_after_ms},
            {"para_threshold", &para_threshold},
            {"para_min_ms", &para_min_ms},
        };
        for (const auto& o : options) {
            if (name == o.name) {
                *o.value = value;
                return true;
            }
        }
        return false;
    }
};

class euphon_turns {
public:
    euphon_turns_config config;

    // The next 20 ms frame. Events are appended to `out`.
    void step(const euphon_vadr_frame& p, bool agent_active, std::deque<crispasr_turn_event>& out) {
        const euphon_turns_config& c = config;
        s.t++;
        const double now = seconds(s.t);
        auto emit = [&](int type, double at, double probability, bool timeout = false) {
            out.push_back({type, timeout ? 1 : 0, now, at, (float)probability});
        };

        bool started = false, ended = false;
        if (!s.speech) {
            s.on = p.vad >= c.vad_on ? s.on + 1 : 0;
            if (s.on == 1)
                s.onset = s.t - 1;
            if (s.on >= frames(c.vad_min_on_ms)) {
                s.speech = started = true;
                s.off = 0;
                emit(CRISPASR_TURN_SPEECH_START, seconds(s.onset), p.vad);
            }
        } else {
            s.off = p.vad < c.vad_off ? s.off + 1 : 0;
            if (s.off == 1)
                s.offset = s.t - 1;
            if (s.off >= frames(c.vad_min_off_ms)) {
                s.speech = false;
                ended = true;
                s.on = 0;
                emit(CRISPASR_TURN_SPEECH_END, seconds(s.offset), p.vad);
            }
        }

        // Speech over the agent: an interruption, or a short response ("mm-hm").
        if (started) {
            if (agent_active) {
                s.overlap = true;
                s.overlap_hits = 0;
                s.decided = false;
            } else {
                s.turn = true;
                s.awaiting = false;
            }
        }
        if (s.overlap && !s.decided) {
            if (!agent_active) { // it stopped by itself: a normal turn
                s.overlap = false;
                s.turn = true;
            } else if (s.speech) {
                s.overlap_hits = p.barge_in >= c.barge_threshold ? s.overlap_hits + 1 : 0;
                if (s.overlap_hits >= frames(c.barge_min_ms)) {
                    s.decided = s.turn = true;
                    emit(CRISPASR_TURN_BARGE_IN, seconds(s.onset), p.barge_in);
                }
            }
            if (ended && !s.decided) {
                s.overlap = false;
                emit(CRISPASR_TURN_USER_BACKCHANNEL, seconds(s.onset), p.barge_in);
            }
        }
        if (s.overlap && s.decided && ended)
            s.overlap = false;
        if (s.turn && s.turn_start < 0)
            s.turn_start = now;

        if (s.turn && !s.speech && !s.overlap) {
            const double silence_ms = seconds(s.t - s.offset) * 1000;
            const bool sure = p.eot >= c.eot_threshold;
            if (silence_ms >= c.eot_min_silence_ms && (sure || silence_ms >= c.eot_max_silence_ms)) {
                close();
                s.closed_at = s.t;
                s.awaiting = true;
                emit(CRISPASR_TURN_END_OF_TURN, seconds(s.offset), p.eot, !sure);
            }
        }

        // The agent may react while the user goes on.
        if (s.turn && !agent_active && !s.overlap && now - s.last_bc >= c.bc_min_gap_s &&
            now - s.turn_start >= c.bc_after_s && (c.bc_in_pauses == 0 || p.vad < c.vad_on) && p.eot < c.bc_max_eot &&
            p.backchannel >= std::min(0.99, c.bc_threshold)) {
            emit(CRISPASR_TURN_BACKCHANNEL, now, p.backchannel);
            s.last_bc = now;
        }

        if (s.awaiting) {
            if (agent_active || s.speech) {
                s.awaiting = false;
            } else if (seconds(s.t - s.closed_at) * 1000 >= c.filler_after_ms) {
                s.awaiting = false;
                emit(CRISPASR_TURN_FILLER, now, 0);
            }
        }

        const float para[4] = {p.user_laugh, p.raised_voice, p.whisper, p.filled_pause};
        for (int i = 0; i < 4; i++) {
            if (para[i] >= c.para_threshold) {
                if (++s.para[i] == frames(c.para_min_ms))
                    emit(CRISPASR_TURN_USER_LAUGH + i, seconds(s.t - s.para[i]), para[i]);
            } else {
                s.para[i] = 0;
            }
        }
    }

    // The application ended the turn: no END_OF_TURN follows for it.
    void close() {
        s.turn = s.awaiting = false;
        s.turn_start = -1;
    }
    bool turn_open() const { return s.turn; }
    void reset() { s = {}; }

private:
    struct State {
        int64_t t = 0, onset = 0, offset = 0, closed_at = 0; // in frames
        int on = 0, off = 0, overlap_hits = 0;
        bool speech = false, turn = false, overlap = false, decided = false, awaiting = false;
        double turn_start = -1, last_bc = -1e9;
        std::array<int, 4> para{};
    } s;

    static double seconds(int64_t frame) { return (double)(frame * EUPHON_VADR_HOP) / EUPHON_VADR_SAMPLE_RATE; }
    static int frames(double ms) { return std::max(1, (int)std::nearbyint(ms / 20)); }
};
