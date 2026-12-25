// #634: test the actual CLI/server adapter, not a duplicated selection policy.
// Rename the runtime ABI in this translation unit so the test can link the
// normal crispasr-lib (whisper_params defaults) while using tiny, model-free
// voice packs whose PCM identifies the voice actually loaded.
#define kokoro_context test634_context
#define kokoro_context_default_params test634_context_default_params
#define kokoro_init_from_file test634_init_from_file
#define kokoro_free test634_free
#define kokoro_load_voice_pack test634_load_voice_pack
#define kokoro_set_length_scale test634_set_length_scale
#define kokoro_set_language test634_set_language
#define kokoro_synthesize test634_synthesize
#define kokoro_synthesize_phonemes test634_synthesize_phonemes
#define kokoro_pcm_free test634_pcm_free
#define crispasr_kokoro_resolve_model_for_lang test634_resolve_model_for_lang
#define crispasr_kokoro_resolve_fallback_voice test634_resolve_fallback_voice
#define crispasr_kokoro_lang_has_native_voice test634_lang_has_native_voice
#define crispasr_kokoro_lang_is_german test634_lang_is_german
#define crispasr_make_kokoro_backend test634_make_backend
#include "../examples/cli/crispasr_backend_kokoro.cpp"

#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>

struct test634_context {
    float voice = 0.0f;
};

namespace {
int loads = 0;
int syntheses = 0;
std::string last_path;
std::string last_language;

struct TempVoices {
    std::filesystem::path dir;
    TempVoices() {
        const auto base = std::filesystem::temp_directory_path();
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int i = 0; i < 100; ++i) {
            dir = base / ("crispasr-kokoro-634-" + std::to_string(stamp) + "-" + std::to_string(i));
            if (std::filesystem::create_directory(dir))
                return;
        }
        throw std::runtime_error("could not create voice test directory");
    }
    ~TempVoices() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    void write(const std::string& filename, const std::string& content) const {
        std::ofstream file(dir / filename, std::ios::binary);
        file << content;
        if (!file)
            throw std::runtime_error("could not write voice fixture");
    }
};
} // namespace

extern "C" kokoro_context_params test634_context_default_params() {
    return {};
}
extern "C" test634_context* test634_init_from_file(const char*, kokoro_context_params) {
    return new test634_context;
}
extern "C" void test634_free(test634_context* ctx) {
    delete ctx;
}
extern "C" int test634_load_voice_pack(test634_context* ctx, const char* path) {
    ++loads;
    last_path = path;
    std::ifstream file(path);
    float voice = 0.0f;
    if (!(file >> voice))
        return -1;
    ctx->voice = voice;
    return 0;
}
extern "C" void test634_set_length_scale(test634_context*, float) {}
extern "C" int test634_set_language(test634_context*, const char* lang) {
    last_language = lang;
    return 0;
}
extern "C" float* test634_synthesize(test634_context* ctx, const char*, int* n) {
    ++syntheses;
    auto* pcm = static_cast<float*>(std::malloc(sizeof(float)));
    if (!pcm) {
        *n = 0;
        return nullptr;
    }
    *n = 1;
    *pcm = ctx->voice;
    return pcm;
}
extern "C" float* test634_synthesize_phonemes(test634_context* ctx, const char* text, int* n) {
    return test634_synthesize(ctx, text, n);
}
extern "C" void test634_pcm_free(float* pcm) {
    std::free(pcm);
}
extern "C" int test634_resolve_model_for_lang(const char*, const char*, char*, int) {
    return 1;
}
extern "C" int test634_resolve_fallback_voice(const char*, const char*, char*, int, char*, int) {
    return 1;
}
extern "C" bool test634_lang_has_native_voice(const char*) {
    return true;
}
extern "C" bool test634_lang_is_german(const char*) {
    return false;
}

TEST_CASE("#634 Kokoro resolves and switches requested voice packs on one backend", "[unit][kokoro]") {
    TempVoices files;
    files.write("kokoro-voice-af_heart.gguf", "1");
    files.write("voice-b.gguf", "2");
    files.write("voice-b.wav", "not the GGUF");
    whisper_params p;
    p.model = (files.dir / "model.gguf").string();
    p.language = "en";
    p.tts_voice_dir = files.dir.string();
    auto backend = test634_make_backend();
    REQUIRE(backend->init(p));
    loads = syntheses = 0;

    // Server /v1/voices lists the stem, not the full path.
    p.tts_voice = "kokoro-voice-af_heart";
    REQUIRE(backend->synthesize("hello", p) == std::vector<float>{1.0f});
    CHECK(last_path == crispasr_voice::resolve_voice_path(p.tts_voice, p.tts_voice_dir));
    p.tts_voice = "voice-b";
    REQUIRE(backend->synthesize("hello", p) == std::vector<float>{2.0f});
    CHECK(last_path == crispasr_voice::resolve_voice_path(p.tts_voice, p.tts_voice_dir));
    CHECK(loads == 2);
    REQUIRE(backend->synthesize("hello", p) == std::vector<float>{2.0f});
    CHECK(loads == 2); // same pack need not reload for each chunk

    // Omitted voice restores the sibling default, not the last request.
    p.tts_voice.clear();
    REQUIRE(backend->synthesize("hello", p) == std::vector<float>{1.0f});
    CHECK(loads == 3);

    // Explicit local --voice path remains supported.
    p.tts_voice = (files.dir / "voice-b.gguf").string();
    REQUIRE(backend->synthesize("hello", p) == std::vector<float>{2.0f});

    // Streaming fallback shares synthesize(), hence the same voice selection.
    p.tts_voice = "kokoro-voice-af_heart";
    std::vector<float> streamed;
    backend->synthesize_streaming(
        "hello", p, [&](const float* pcm, int n, bool) { streamed.insert(streamed.end(), pcm, pcm + n); });
    CHECK(streamed == std::vector<float>{1.0f});
}

TEST_CASE("Kokoro without --voice speaks French and Spanish with their own voices", "[unit][kokoro]") {
    TempVoices files;
    files.write("kokoro-voice-af_heart.gguf", "1");
    files.write("kokoro-voice-ff_siwis.gguf", "2");
    files.write("kokoro-voice-ef_dora.gguf", "3");
    whisper_params p;
    p.model = (files.dir / "model.gguf").string();
    p.language = "fr";
    auto backend = test634_make_backend();
    REQUIRE(backend->init(p));
    CHECK(backend->synthesize("x", p) == std::vector<float>{2.0f});
    p.language = "es-MX";
    CHECK(backend->synthesize("x", p) == std::vector<float>{3.0f});
    for (const char* lang : {"en", "it", ""}) {
        p.language = lang;
        CHECK(backend->synthesize("x", p) == std::vector<float>{1.0f});
        CHECK(last_language == (*lang ? lang : "en-us")); // each request's own, not the one at start
    }
    // Older downloads lack the pack.
    std::filesystem::remove(files.dir / "kokoro-voice-ff_siwis.gguf");
    p.language = "fr";
    CHECK(backend->synthesize("x", p) == std::vector<float>{1.0f});
}

TEST_CASE("KittenTTS without --voice speaks with its own voice, not Kokoro's", "[unit][kokoro]") {
    TempVoices files;
    files.write("kokoro-voice-af_heart.gguf", "1");
    files.write("kokoro-voice-ff_siwis.gguf", "2");
    files.write("kitten-voice-bella.gguf", "3");
    whisper_params p;
    p.model = (files.dir / "kitten-tts-nano-0.8-f16.gguf").string();
    auto backend = test634_make_backend();
    REQUIRE(backend->init(p));
    for (const char* lang : {"en", "fr", "de", ""}) {
        p.language = lang;
        CHECK(backend->synthesize("x", p) == std::vector<float>{3.0f});
    }
}

TEST_CASE("#634 Kokoro rejects failed and missing packs rather than reusing the last voice", "[unit][kokoro]") {
    TempVoices files;
    files.write("voice-a.gguf", "1");
    files.write("voice-b.gguf", "invalid");
    whisper_params p;
    p.model = (files.dir / "model.gguf").string();
    p.language = "en";
    p.tts_voice_dir = files.dir.string();
    auto backend = test634_make_backend();
    REQUIRE(backend->init(p));
    loads = syntheses = 0;
    p.tts_voice = "voice-a";
    REQUIRE(backend->synthesize("hello", p) == std::vector<float>{1.0f});
    p.tts_voice = "voice-b";
    CHECK(backend->synthesize("hello", p).empty());
    CHECK(backend->synthesize("hello", p).empty());
    CHECK(loads == 3); // failed load is never cached
    CHECK(syntheses == 1);

    files.write("voice-b.gguf", "2");
    REQUIRE(backend->synthesize("hello", p) == std::vector<float>{2.0f});
    files.write("voice-b.gguf", "30");
    REQUIRE(backend->synthesize("hello", p) == std::vector<float>{30.0f});
    std::filesystem::remove(files.dir / "voice-b.gguf");
    CHECK(backend->synthesize("hello", p).empty());

    p.tts_voice.clear(); // no sibling default in this directory
    CHECK(backend->synthesize("hello", p).empty());
    p.tts_voice = "voice-a";
    REQUIRE(backend->synthesize("hello", p) == std::vector<float>{1.0f});
    backend->shutdown();
    REQUIRE(backend->init(p));
    REQUIRE(backend->synthesize("hello", p) == std::vector<float>{1.0f});
}
