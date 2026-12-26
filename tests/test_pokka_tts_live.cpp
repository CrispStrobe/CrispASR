// tests/test_pokka_tts_live.cpp -- live tests for the Pokka TTS backend (bgub/pokka).
//
// Model: CRISPASR_MODEL_POKKA = a pokka GGUF (models/convert-pokka-to-gguf.py). The frontend tests also run
// against the weight-free frontend GGUF (`--frontend-only`) given as POKKA_FRONTEND_GGUF.
//
//  * frontend corpus: every line of tests/data/pokka_en_corpus.txt must encode to exactly the token ids the
//    upstream oracle (pokka._native, pokka-tts 1.0.5) produced -- tests/data/pokka_en_corpus.expected.jsonl,
//    written by tools/pokka_frontend_parity.py --expected-out (varieties none and en-GB).
//  * synthesis: non-silent 24 kHz audio of a plausible length. Intelligibility is the TTS->ASR roundtrip's job, not
//    this one.

#include "pokka_frontend.h"
#include "pokka_tts.h"

#include "../examples/json.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <cstring>
#include <vector>

#ifndef POKKA_TEST_DATA_DIR
#define POKKA_TEST_DATA_DIR "tests/data"
#endif

namespace {

constexpr double kPi = 3.14159265358979323846;

bool exists(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

// env-live-tests.sh exports default paths whether or not the file is there: a missing file is a skip
std::string frontend_gguf() {
    for (const char* k : {"POKKA_FRONTEND_GGUF", "CRISPASR_MODEL_POKKA"}) {
        const char* v = std::getenv(k);
        if (v && *v && exists(v)) {
            return v;
        }
    }
    return {};
}

std::vector<std::string> corpus_lines() {
    std::ifstream in(std::string(POKKA_TEST_DATA_DIR) + "/pokka_en_corpus.txt");
    std::vector<std::string> out;
    std::string line;
    while (std::getline(in, line)) {
        std::string t;
        for (size_t k = 0; k < line.size(); k++) {
            if (line[k] == '\\' && k + 1 < line.size() && line[k + 1] == 'n') {
                t.push_back('\n');
                k++;
            } else {
                t.push_back(line[k]);
            }
        }
        out.push_back(t);
    }
    return out;
}

} // namespace

TEST_CASE("pokka-tts: frontend token ids match the upstream oracle on the English corpus", "[pokka][live]") {
    const std::string gguf = frontend_gguf();
    if (gguf.empty()) {
        SKIP("POKKA_FRONTEND_GGUF / CRISPASR_MODEL_POKKA not set / not present");
        return;
    }
    pokka_fe::Frontend fe;
    std::string err;
    REQUIRE(fe.load_gguf(gguf, &err));
    const auto lines = corpus_lines();
    REQUIRE(lines.size() >= 300);
    std::ifstream exp(std::string(POKKA_TEST_DATA_DIR) + "/pokka_en_corpus.expected.jsonl");
    REQUIRE(exp.good());
    std::string row;
    size_t n = 0, bad = 0;
    while (std::getline(exp, row)) {
        auto j = nlohmann::json::parse(row);
        const std::string variety = j["variety"].get<std::string>() == "none" ? "" : j["variety"].get<std::string>();
        const size_t i = j["i"].get<size_t>();
        REQUIRE(i < lines.size());
        const auto want = j["ids"].get<std::vector<int32_t>>();
        const auto got = fe.encode("en", lines[i], variety);
        if (got != want) {
            bad++;
            UNSCOPED_INFO("line " << i << " (variety '" << variety << "') differs: " << lines[i]);
        }
        n++;
    }
    INFO(bad << " of " << n << " encodings differ");
    REQUIRE(n >= 600);
    CHECK(bad == 0);
}

TEST_CASE("pokka-tts: synthesize produces non-silent 24 kHz audio", "[pokka][live]") {
    const char* model = std::getenv("CRISPASR_MODEL_POKKA");
    if (!model || !*model || !exists(model)) {
        SKIP("CRISPASR_MODEL_POKKA not set / not present");
        return;
    }
    auto p = pokka_tts_context_default_params();
    p.n_threads = 4;
    p.verbosity = 0;
    p.use_gpu = false;
    auto* ctx = pokka_tts_init_from_file(model, p);
    REQUIRE(ctx != nullptr);
    REQUIRE(pokka_tts_sample_rate(ctx) == 24000);
    REQUIRE(pokka_tts_n_voices(ctx) >= 1);
    REQUIRE(pokka_tts_set_voice(ctx, "en-us-f", nullptr) == 0);
    int n = 0;
    float* pcm = pokka_tts_synthesize(ctx, "The quick brown fox jumps over the lazy dog.", "en", nullptr, &n);
    REQUIRE(pcm != nullptr);
    // ~2-4 s of speech for this sentence (upstream: ~2.6 s); far outside means a broken EOS / length path
    CHECK(n > 24000);
    CHECK(n < 24000 * 8);
    double ss = 0.0;
    for (int i = 0; i < n; i++) {
        REQUIRE(std::isfinite(pcm[i]));
        ss += (double)pcm[i] * pcm[i];
    }
    CHECK(std::sqrt(ss / std::max(1, n)) > 0.01);
    pokka_tts_pcm_free(pcm);
    pokka_tts_free(ctx);
}

TEST_CASE("pokka-tts: voice cloning encodes 5 s to 63 latent frames and synthesizes with them", "[pokka][live]") {
    const char* model = std::getenv("CRISPASR_MODEL_POKKA");
    if (!model || !*model || !exists(model)) {
        SKIP("CRISPASR_MODEL_POKKA not set / not present");
        return;
    }
    auto p = pokka_tts_context_default_params();
    p.n_threads = 4;
    p.verbosity = 0;
    p.use_gpu = false;
    auto* ctx = pokka_tts_init_from_file(model, p);
    REQUIRE(ctx != nullptr);
    // 6 s of a voiced-like harmonic signal: only the first 5 s (120000 samples) may be encoded -> 63 frames
    // (Mimi pads to a multiple of 1920 samples). Parity of the encoder itself: crispasr-diff pokka (clone ref).
    std::vector<float> sig(24000 * 6);
    for (size_t i = 0; i < sig.size(); i++) {
        const double t = (double)i / 24000.0, f0 = 120.0 + 30.0 * std::sin(2.0 * kPi * 0.7 * t);
        sig[i] = (float)(0.2 * std::sin(2.0 * kPi * f0 * t) + 0.1 * std::sin(4.0 * kPi * f0 * t));
    }
    int nf = 0;
    float* lat = pokka_tts_encode_voice(ctx, sig.data(), (int)sig.size(), &nf);
    REQUIRE(lat != nullptr);
    CHECK(nf == 63);
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < nf * 32; i++) {
        REQUIRE(std::isfinite(lat[i]));
        mean += lat[i];
    }
    mean /= nf * 32;
    for (int i = 0; i < nf * 32; i++)
        var += (lat[i] - mean) * (lat[i] - mean);
    CHECK(var / (nf * 32) > 1e-3);
    pokka_tts_pcm_free(lat);
    REQUIRE(pokka_tts_set_voice_pcm(ctx, sig.data(), (int)sig.size()) == 0);
    int n = 0;
    float* pcm = pokka_tts_synthesize(ctx, "Hello there.", "en", nullptr, &n);
    REQUIRE(pcm != nullptr);
    CHECK(n > 0);
    for (int i = 0; i < n; i++)
        REQUIRE(std::isfinite(pcm[i]));
    pokka_tts_pcm_free(pcm);
    pokka_tts_free(ctx);
}

TEST_CASE("pokka-tts: per-language default voices and missing-voice errors", "[pokka][live]") {
    const char* model = std::getenv("CRISPASR_MODEL_POKKA");
    if (!model || !*model || !exists(model)) {
        SKIP("CRISPASR_MODEL_POKKA not set / not present");
        return;
    }
#ifdef POKKA_TTS_STUB
    SKIP("the Pokka runtime is not in this build yet (src/pokka_tts_stub.cpp)");
    return;
#endif
    auto p = pokka_tts_context_default_params();
    p.n_threads = 4;
    p.verbosity = 0;
    p.use_gpu = false;
    auto* ctx = pokka_tts_init_from_file(model, p);
    REQUIRE(ctx != nullptr);
    std::vector<int32_t> ids(256);
    const int n_de = pokka_tts_encode_text(ctx, "Guten Morgen.", "de", nullptr, ids.data(), (int)ids.size());
    if (n_de < 0) {
        pokka_tts_free(ctx);
        SKIP("GGUF converted before the multilingual frontend (no frontend.fr_ipa / readings blobs)");
        return;
    }
    // German text, no explicit voice: the German default preset, not the English one
    REQUIRE(pokka_tts_set_voice(ctx, nullptr, nullptr) == 0);
    int n = 0;
    float* pcm = pokka_tts_synthesize(ctx, "Guten Morgen.", "de", nullptr, &n);
    REQUIRE(pcm != nullptr);
    CHECK(n > 0);
    pokka_tts_pcm_free(pcm);
    // "auto" decides once: the second chunk has no German stop word, and upstream would read it as English
    const char* room = "Das Zimmer ist frei und wir vermieten es auch f\u00fcr eine kurze Zeit.\n\n"
                       "Raum 12, 25 Euro pro Monat.";
    int n_german = 0, n_auto = 0;
    float* de = pokka_tts_synthesize(ctx, room, "de", nullptr, &n_german);
    float* detected = pokka_tts_synthesize(ctx, room, "auto", nullptr, &n_auto);
    REQUIRE(de != nullptr);
    REQUIRE(detected != nullptr);
    CHECK(n_german == n_auto);
    CHECK(std::equal(de, de + n_german, detected, detected + n_auto));
    pokka_tts_pcm_free(de);
    pokka_tts_pcm_free(detected);
    // a language without a preset in this model must fail instead of borrowing another language's voice
    bool has_nl = false;
    for (int i = 0; i < pokka_tts_n_voices(ctx); i++) {
        const std::string info = pokka_tts_voice_info(ctx, i);
        has_nl |= info.find("\tnl\t") != std::string::npos;
    }
    if (!has_nl) {
        n = 0;
        CHECK(pokka_tts_synthesize(ctx, "Goedemorgen.", "nl", nullptr, &n) == nullptr);
    }
    // an explicit preset still works for any language token
    REQUIRE(pokka_tts_set_voice(ctx, pokka_tts_voice_id(ctx, 0), nullptr) == 0);
    pcm = pokka_tts_synthesize(ctx, "Goedemorgen.", "nl", nullptr, &n);
    REQUIRE(pcm != nullptr);
    pokka_tts_pcm_free(pcm);
    pokka_tts_free(ctx);
}

TEST_CASE("pokka-tts: Japanese through the Open JTalk dictionary companion", "[pokka][live]") {
    const char* model = std::getenv("CRISPASR_MODEL_POKKA");
    if (!model || !*model || !exists(model)) {
        SKIP("CRISPASR_MODEL_POKKA not set / not present");
        return;
    }
#ifdef POKKA_TTS_STUB
    SKIP("the Pokka runtime is not in this build yet (src/pokka_tts_stub.cpp)");
    return;
#endif
    auto p = pokka_tts_context_default_params();
    p.n_threads = 4;
    p.verbosity = 0;
    p.use_gpu = false;
    auto* ctx = pokka_tts_init_from_file(model, p);
    REQUIRE(ctx != nullptr);
    std::vector<int32_t> probe(8);
    if (pokka_tts_encode_text(ctx, "Guten Morgen.", "de", nullptr, probe.data(), (int)probe.size()) < 0) {
        pokka_tts_free(ctx);
        SKIP("GGUF converted before the multilingual frontend");
        return;
    }
    const char* text = "東京駅から新幹線に乗って大阪へ行きました。";
    const char* dict = std::getenv("CRISPASR_POKKA_JA_DICT");
    if (!dict || !*dict || !exists(dict)) {
        // without the companion, Japanese is reported as needing it (and encoding fails rather than guessing)
        if (pokka_tts_needs_japanese_dict(ctx, text, "ja") == 1)
            CHECK(pokka_tts_encode_text(ctx, text, "ja", nullptr, nullptr, 0) < 0);
        pokka_tts_free(ctx);
        SKIP("CRISPASR_POKKA_JA_DICT (pokka-ja-dict.gguf) not set / not present");
        return;
    }
    CHECK(pokka_tts_needs_japanese_dict(ctx, text, "ja") == 0); // found at init through the environment
    std::vector<int32_t> ids(512);
    const int n_ids = pokka_tts_encode_text(ctx, text, "auto", nullptr, ids.data(), (int)ids.size());
    REQUIRE(n_ids > 10);
    // <|lang:ja|> first, then Open JTalk mora tokens (<ja:..>, not literal BPE of the kanji)
    CHECK(ids[0] == 11978);
    int phonetic = 0;
    for (int i = 1; i < n_ids; i++)
        phonetic += ids[i] >= 11806 && ids[i] <= 11900; // the 95 <ja:..> tokens of tokenizer-v5 (frontend-pin.json)
    CHECK(phonetic > n_ids / 2);
    int n = 0;
    float* pcm = pokka_tts_synthesize(ctx, text, "ja", nullptr, &n);
    REQUIRE(pcm != nullptr);
    CHECK(n > 24000);
    pokka_tts_pcm_free(pcm);
    pokka_tts_free(ctx);
}

TEST_CASE("pokka-tts: Japanese homographs through the Sudachi companion", "[pokka][live]") {
    const char* model = std::getenv("CRISPASR_MODEL_POKKA");
    const char* dict = std::getenv("CRISPASR_POKKA_JA_DICT");
    const char* sudachi = std::getenv("CRISPASR_POKKA_JA_SUDACHI");
    if (!model || !*model || !exists(model) || !dict || !*dict || !exists(dict) || !sudachi || !*sudachi ||
        !exists(sudachi)) {
        SKIP("CRISPASR_MODEL_POKKA / CRISPASR_POKKA_JA_DICT / CRISPASR_POKKA_JA_SUDACHI not set / not present");
        return;
    }
#ifdef POKKA_TTS_STUB
    SKIP("the Pokka runtime is not in this build yet (src/pokka_tts_stub.cpp)");
    return;
#endif
    auto p = pokka_tts_context_default_params();
    p.n_threads = 4;
    p.verbosity = 0;
    p.use_gpu = false;
    auto* ctx = pokka_tts_init_from_file(model, p);
    REQUIRE(ctx != nullptr);
    CHECK(pokka_tts_needs_japanese_sudachi(ctx, "風", "ja") == 0); // discovered through the environment
    // upstream (pokka 1.0.5 + pyopenjtalk-plus 0.4.1.post11 + SudachiPy 0.7.0) reads the second 風 as フウ: Sudachi's
    // homograph pass; without Sudachi it would stay カゼ (…, 11816, 11833, 11848, …)
    const std::vector<int32_t> expected = {11978, 11816, 11833, 11817, 11900, 11824, 11888, 11847, 11900,
                                           11858, 11811, 11848, 11900, 11858, 11899, 11820, 11900};
    std::vector<int32_t> ids(64);
    const int n = pokka_tts_encode_text(ctx, "風がこんな風に吹く", "ja", nullptr, ids.data(), (int)ids.size());
    REQUIRE(n == (int)expected.size());
    ids.resize((size_t)n);
    CHECK(ids == expected);
    pokka_tts_free(ctx);
}

TEST_CASE("pokka-tts: chunked synthesis concatenates to the one-shot output", "[pokka][live]") {
    const char* model = std::getenv("CRISPASR_MODEL_POKKA");
    if (!model || !*model || !exists(model)) {
        SKIP("CRISPASR_MODEL_POKKA not set / not present");
        return;
    }
#ifdef POKKA_TTS_STUB
    SKIP("the Pokka runtime is not in this build yet (src/pokka_tts_stub.cpp)");
    return;
#endif
    auto p = pokka_tts_context_default_params();
    p.n_threads = 4;
    p.verbosity = 0;
    p.use_gpu = false;
    auto* ctx = pokka_tts_init_from_file(model, p);
    REQUIRE(ctx != nullptr);
    // two sentences over the chunk minimum -> a plan of two chunks with a pause between them
    const char* text = "The morning train was late again, so we walked along the river to the old bridge. "
                       "By the time we reached the station, the sun had already risen over the hills.";
    int n_one = 0;
    float* one = pokka_tts_synthesize(ctx, text, "en", nullptr, &n_one);
    REQUIRE(one != nullptr);
    struct Collect {
        std::vector<float> pcm;
        std::vector<int> sizes;
        int finals = 0, stop_after = 0;
    } all;
    auto cb = [](const float* pcm, int n, int is_final, void* u) -> int {
        auto* c = (Collect*)u;
        c->pcm.insert(c->pcm.end(), pcm, pcm + n);
        c->sizes.push_back(n);
        c->finals += is_final;
        return c->stop_after > 0 && (int)c->sizes.size() >= c->stop_after ? 1 : 0;
    };
    const int n_chunks = pokka_tts_synthesize_chunked(ctx, text, "en", nullptr, cb, &all);
    REQUIRE(n_chunks >= 2);
    CHECK(n_chunks == (int)all.sizes.size());
    CHECK(all.finals == 1);
    REQUIRE((int)all.pcm.size() == n_one);
    CHECK(std::memcmp(all.pcm.data(), one, sizeof(float) * (size_t)n_one) == 0); // bit for bit
    CHECK(all.sizes[0] < n_one);                                                 // the first chunk arrived alone
    Collect first;
    first.stop_after = 1; // a nonzero return stops after the first chunk
    CHECK(pokka_tts_synthesize_chunked(ctx, text, "en", nullptr, cb, &first) == 1);
    CHECK(first.sizes.size() == 1);
    pokka_tts_pcm_free(one);
    pokka_tts_free(ctx);
}

TEST_CASE("pokka-tts: streamed vocoder blocks equal the offline vocoder", "[pokka][live]") {
    const char* model = std::getenv("CRISPASR_MODEL_POKKA");
    if (!model || !*model || !exists(model)) {
        SKIP("CRISPASR_MODEL_POKKA not set / not present");
        return;
    }
#ifdef POKKA_TTS_STUB
    SKIP("the Pokka runtime is not in this build yet (src/pokka_tts_stub.cpp)");
    return;
#endif
    auto p = pokka_tts_context_default_params();
    p.n_threads = 4;
    p.verbosity = 0;
    p.use_gpu = false;
    p.trim_silence = false; // raw vocoder blocks: no streaming trimmer, no fades
    p.edge_fade_samples = 0;
    auto* ctx = pokka_tts_init_from_file(model, p);
    REQUIRE(ctx != nullptr);
    const char* text = "The morning train was late again."; // one chunk
    std::vector<int32_t> ids(256);
    const int n_ids = pokka_tts_encode_text(ctx, text, "en", nullptr, ids.data(), (int)ids.size());
    REQUIRE(n_ids > 0);
    int n_off = 0;
    float* off = pokka_tts_synthesize_tokens(ctx, ids.data(), n_ids, p.seed, &n_off, nullptr);
    REQUIRE(off != nullptr);
    struct Blocks {
        std::vector<float> pcm;
        std::vector<int> sizes;
    } b;
    const int n = pokka_tts_synthesize_stream(
        ctx, text, "en", nullptr,
        [](const float* pcm, int k, int, void* u) -> int {
            auto* x = (Blocks*)u;
            x->pcm.insert(x->pcm.end(), pcm, pcm + k);
            x->sizes.push_back(k);
            return 0;
        },
        &b);
    REQUIRE(n >= 3);
    REQUIRE((int)b.pcm.size() == n_off);
    double maxd = 0;
    for (int i = 0; i < n_off; i++)
        maxd = std::max(maxd, (double)std::fabs(b.pcm[i] - off[i]));
    CHECK(maxd < 1e-4); // windowed rendering == the whole-chunk vocoder (summation order only)
    // upstream's cadence: lookahead + 1 = 3 frames first, whole frames (1920 samples) throughout
    CHECK(b.sizes[0] == 1920);
    for (int s : b.sizes)
        CHECK(s % 1920 == 0);
    pokka_tts_pcm_free(off);
    pokka_tts_free(ctx);
}
