// crispasr_turns_cli.cpp — see crispasr_turns_cli.h.

#include "crispasr_turns_cli.h"

#include "common-crispasr.h" // read_audio_data
#include "crispasr.h"
#include "crispasr_output.h" // crispasr_json_escape
#include "crispasr_turn_names.h"
#include "crispasr_vad_cli.h"
#include "whisper_params.h"

#include "core/audio_window.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

int crispasr_run_turns(const whisper_params& params) {
    const bool json = params.turns_format == "json";
    if (!json && !params.turns_format.empty() && params.turns_format != "text") {
        fprintf(stderr, "crispasr: error: unknown --turns-format '%s' (expected text or json)\n",
                params.turns_format.c_str());
        return 1;
    }

    whisper_params vad = params;
    if (vad.vad_model.empty() || vad.vad_model == "auto" || vad.vad_model == "default")
        vad.vad_model = "euphon";
    if (!crispasr_vad_is_euphon(vad)) {
        fprintf(stderr, "crispasr: error: --turns needs an Euphon VAD-R model (-vm euphon), not '%s'\n",
                vad.vad_model.c_str());
        return 1;
    }
    const std::string path = crispasr_resolve_vad_model(vad);
    std::unique_ptr<crispasr_turns, void (*)(crispasr_turns*)> turns(
        path.empty() ? nullptr : crispasr_turns_open(path.c_str(), params.n_threads), crispasr_turns_free);
    if (!turns) {
        fprintf(stderr, "crispasr: error: cannot load the turn-taking model '%s'\n", vad.vad_model.c_str());
        return 11;
    }
    for (const std::string& option : params.turns_options) {
        const size_t eq = option.find('=');
        const std::string name = option.substr(0, eq), text = eq == std::string::npos ? "" : option.substr(eq + 1);
        char* end = nullptr;
        const double value = std::strtod(text.c_str(), &end);
        if (text.empty() || *end || crispasr_turns_set_option(turns.get(), name.c_str(), value) != 0) {
            fprintf(stderr,
                    "crispasr: error: bad --turns-set '%s' (expected NAME=NUMBER; include/crispasr.h lists the "
                    "names at crispasr_turns_set_option)\n",
                    option.c_str());
            return 1;
        }
    }

    constexpr int SR = 16000;
    int rc = 0;
    for (const std::string& fname : params.fname_inp) {
        std::vector<float> mono;
        std::vector<std::vector<float>> channels;
        if (!read_audio_data(fname, mono, channels, /*stereo=*/true) || channels.size() < 2 ||
            channels[0].size() != channels[1].size()) {
            fprintf(stderr, "crispasr: error: failed to read audio '%s'\n", fname.c_str());
            rc = 20;
            continue;
        }
        // The reader copies a mono file into both channels. An agent that says
        // exactly what the user says is no agent either way.
        const bool has_agent = channels[0] != channels[1];
        const auto window =
            core_audio_window::compute((int64_t)channels[0].size(), params.offset_t_ms, params.duration_ms, SR);
        if (window.active)
            for (auto& ch : channels)
                core_audio_window::trim(ch, window);
        const double t0 = window.active ? (double)window.start / SR : 0.0;
        if (!params.no_prints)
            fprintf(stderr, "crispasr: turn-taking in '%s': %s\n", fname.c_str(),
                    has_agent ? "user left, agent right" : "one channel, the user; the agent is silent");

        if (json && params.fname_inp.size() > 1)
            printf("{\"file\":\"%s\"}\n", crispasr_json_escape(fname).c_str());
        else if (!json && params.fname_inp.size() > 1)
            printf("# %s\n", fname.c_str());

        crispasr_turns_reset(turns.get());
        const int n = (int)channels[0].size();
        // In pieces, so that a long recording prints while it is computed.
        for (int i = 0; i < n; i += SR) {
            if (crispasr_turns_push(turns.get(), channels[0].data() + i, has_agent ? channels[1].data() + i : nullptr,
                                    std::min(SR, n - i)) < 0) {
                fprintf(stderr, "crispasr: error: turn detection failed for '%s'\n", fname.c_str());
                return 12;
            }
            crispasr_turn_event e;
            while (crispasr_turns_next(turns.get(), &e) == 1) {
                const char* name = crispasr_turn_event_name(e.type);
                if (json)
                    printf("{\"type\":\"%s\",\"time\":%.2f,\"at\":%.2f,\"probability\":%.3f,\"by_timeout\":%s}\n", name,
                           t0 + e.time_s, t0 + e.at_s, e.probability, e.by_timeout ? "true" : "false");
                else
                    printf("%.2f\t%s\t%.2f\t%.3f%s\n", t0 + e.time_s, name, t0 + e.at_s, e.probability,
                           e.by_timeout ? "\ttimeout" : "");
            }
            fflush(stdout);
        }
    }
    return rc;
}
