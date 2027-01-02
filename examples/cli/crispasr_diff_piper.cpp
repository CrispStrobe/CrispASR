// Companion to tools/dump_mms_grc.py. A new directory prevents stale stage files.
#include "crispasr_diff.h"
#include "piper_tts.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: crispasr-diff-piper MODEL.gguf REFERENCE.gguf NEW_DUMP_DIR TEXT\n");
        return 2;
    }
    crispasr_diff::Ref ref;
    std::error_code ec;
    if (!ref.load(argv[2]) || !std::filesystem::create_directory(argv[3], ec))
        return 2;
    auto params = piper_tts_default_params();
    params.use_gpu = false;
    params.n_threads = 2;
    params.noise_scale = params.noise_w = 0;
    params.seed = 7;
    auto* ctx = piper_tts_init_from_file(argv[1], params);
    if (!ctx)
        return 2;
    piper_tts_set_dump_dir(ctx, argv[3]);
    float* pcm = nullptr;
    int rate = 0;
    int n = piper_tts_synthesize(ctx, argv[4], &pcm, &rate);
    piper_tts_free(ctx);
    free(pcm);
    printf("%d samples at %d Hz\n", n, rate);
    bool ok = n > 0 && ref.has("audio") && ref.has("durations");
    for (const char* name : {"enc_output", "enc_proj", "durations", "z_dec", "token_x", "mel", "controls", "audio"}) {
        if (!ref.has(name))
            continue;
        auto file = std::filesystem::path(argv[3]) / (std::string(name) + ".bin");
        std::ifstream in(file, std::ios::binary | std::ios::ate);
        auto count = ref.get_f32(name).second;
        if (!in || in.tellg() != std::streamoff(count * sizeof(float))) {
            fprintf(stderr, "%s missing or unexpected size (expected %zu floats)\n", name, count);
            ok = false;
            continue;
        }
        std::vector<float> data(count);
        if (!in.seekg(0).read(reinterpret_cast<char*>(data.data()), count * sizeof(float)))
            return 2;
        auto r = ref.compare(name, data.data(), count);
        printf("%s max_abs %.7g cos %.7f\n", name, r.max_abs, r.cos_min);
        ok &= r.is_pass() && (std::string(name) != "durations" || r.max_abs == 0);
    }
    return ok ? 0 : 1;
}
