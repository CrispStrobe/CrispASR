// Stubs for model metadata used by the legacy JSON writer. No model is loaded.
#include "crispasr_output.h"
#include "whisper_params.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <utility>

const char* whisper_print_system_info() {
    return "fixture";
}
const char* whisper_model_type_readable(whisper_context*) {
    return "fixture";
}
const char* whisper_lang_str(int) {
    return "ja";
}
whisper_full_params whisper_full_default_params(whisper_sampling_strategy) {
    return {};
}

#define MODEL_VALUE(name)                                                                                              \
    int whisper_##name(whisper_context*) {                                                                             \
        return 1;                                                                                                      \
    }
MODEL_VALUE(is_multilingual)
MODEL_VALUE(model_n_vocab)
MODEL_VALUE(model_n_audio_ctx)
MODEL_VALUE(model_n_audio_state)
MODEL_VALUE(model_n_audio_head)
MODEL_VALUE(model_n_audio_layer)
MODEL_VALUE(model_n_text_ctx)
MODEL_VALUE(model_n_text_state)
MODEL_VALUE(model_n_text_head)
MODEL_VALUE(model_n_text_layer)
MODEL_VALUE(model_n_mels)
MODEL_VALUE(model_ftype)
MODEL_VALUE(full_lang_id)
#undef MODEL_VALUE

static std::string estimate_diarization_speaker(const std::vector<std::vector<float>>&, int64_t, int64_t, bool) {
    return "0";
}

#include "legacy_json.inc"

static crispasr_token token(std::string text, int id, int64_t start, int64_t end, float p, int64_t dtw) {
    crispasr_token t;
    t.text = std::move(text);
    t.id = id;
    t.t0 = start;
    t.t1 = end;
    t.confidence = p;
    t.t_dtw = dtw;
    return t;
}

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;

    crispasr_segment first;
    first.text = "あら、串がない";
    first.t1 = 30;
    first.tokens = {
        token("あら、", 901, 0, 9, .625f, 201),
        token("\xe4\xb8", 940, 9, 17, .75f, 211),
        token("\xb2", 110, 17, 24, .875f, 227),
        token("がない", 902, 24, 30, .5f, 237),
    };

    crispasr_segment tail;
    tail.text = "tail";
    tail.tokens = {token("tail\xe4\xb8", 903, 30, 34, .625f, 240)};

    crispasr_segment next;
    next.text = "next";
    next.tokens = {
        token("\xb2", 904, 34, 36, .625f, 245),
        token(std::string("q\"\\\n\0", 5), 905, 36, 39, .625f, 249),
    };

    whisper_params params;
    params.output_jsn_full = true;
    params.language = "ja";
    std::ofstream out(argv[1], std::ios::binary);
    if (std::string(argv[2]) == "split")
        output_json({first}, out, params, {}, nullptr);
    else
        output_json({tail, next}, out, params, {}, nullptr);
    out.close();
    return out ? 0 : 1;
}
