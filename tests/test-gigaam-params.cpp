// test-gigaam-params.cpp — unit tests for gigaam_context_params defaults,
// null-guard coverage, and the Multilingual-v2 language-hint grammar (on a
// metadata-only GGUF written here; no model weights).

#include <catch2/catch_test_macros.hpp>

#include "gigaam.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

TEST_CASE("gigaam_params: default values are sensible", "[unit][gigaam]") {
    struct gigaam_context_params p = gigaam_context_default_params();

    REQUIRE(p.n_threads >= 1);
    REQUIRE(p.verbosity >= 0);
}

// Defaults-audit guard: pin the shipped use_flash / use_gpu defaults so a
// silent flip fails CI. The manual attention path is the one the per-stage
// diff was validated on; flash must stay opt-in until it has its own A/B.
TEST_CASE("gigaam_params: gpu/flash defaults are pinned", "[unit][gigaam]") {
    struct gigaam_context_params p = gigaam_context_default_params();
    REQUIRE(p.use_gpu == false);
    REQUIRE(p.use_flash == false);
}

TEST_CASE("gigaam_init_from_file: null path returns nullptr", "[unit][gigaam]") {
    struct gigaam_context_params p = gigaam_context_default_params();
    REQUIRE(gigaam_init_from_file(nullptr, p) == nullptr);
}

TEST_CASE("gigaam_init_from_file: empty path returns nullptr", "[unit][gigaam]") {
    struct gigaam_context_params p = gigaam_context_default_params();
    REQUIRE(gigaam_init_from_file("", p) == nullptr);
}

TEST_CASE("gigaam_free: NULL context is a no-op", "[unit][gigaam]") {
    gigaam_free(nullptr);
    SUCCEED("gigaam_free tolerated a NULL ctx.");
}

TEST_CASE("gigaam accessors: NULL context returns zero/empty", "[unit][gigaam]") {
    REQUIRE(gigaam_n_vocab(nullptr) == 0);
    REQUIRE(gigaam_blank_id(nullptr) == 0);
    REQUIRE(gigaam_frame_dur_cs(nullptr) == 0);
    REQUIRE(gigaam_n_mels(nullptr) == 0);
    REQUIRE(gigaam_sample_rate(nullptr) == 0);
    REQUIRE(gigaam_d_model(nullptr) == 0);
    REQUIRE(gigaam_n_layers(nullptr) == 0);
    REQUIRE(gigaam_is_rnnt(nullptr) == 0);
    REQUIRE(gigaam_is_spm(nullptr) == 0);
    REQUIRE(gigaam_is_zapformer(nullptr) == 0);
    REQUIRE(gigaam_n_languages(nullptr) == 0);
    REQUIRE(gigaam_language_code(nullptr, 0) == nullptr);
    REQUIRE(gigaam_get_language(nullptr) == nullptr);
    REQUIRE(gigaam_set_language(nullptr, "ru") == -1);
    REQUIRE(gigaam_est_enc_frames(nullptr, 16000) == 0);
    REQUIRE(std::string(gigaam_token_to_str(nullptr, 0)).empty());
}

TEST_CASE("gigaam stage entry points: NULL context returns nullptr", "[unit][gigaam]") {
    int a = 0, b = 0;
    const float dummy[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    REQUIRE(gigaam_compute_mel(nullptr, dummy, 4, &a, &b) == nullptr);
    REQUIRE(gigaam_run_encoder(nullptr, dummy, 1, 4, &a, &b) == nullptr);
    REQUIRE(gigaam_ctc_log_probs(nullptr, dummy, 1, 4, &a) == nullptr);
    REQUIRE(gigaam_joint_project_encoder(nullptr, dummy, 1, 4, &a) == nullptr);
    REQUIRE(gigaam_predictor_initial(nullptr, &a) == nullptr);
    REQUIRE(gigaam_joint_step(nullptr, dummy, dummy, &a) == nullptr);
    REQUIRE(gigaam_transcribe(nullptr, dummy, 4) == nullptr);
    REQUIRE(gigaam_transcribe_ex(nullptr, dummy, 4, 0) == nullptr);
}

TEST_CASE("gigaam_result_free: NULL result is a no-op", "[unit][gigaam]") {
    gigaam_result_free(nullptr);
    SUCCEED("gigaam_result_free tolerated a NULL result.");
}

TEST_CASE("gigaam_check_language_file: no file, no language list", "[unit][gigaam]") {
    REQUIRE(gigaam_check_language_file(nullptr, "ru") == -1);
    REQUIRE(gigaam_check_language_file("", "ru") == -1);
    REQUIRE(gigaam_check_language_file("/nonexistent/gigaam.gguf", "ru") == -1);
}

namespace {

std::string gigaam_temp_gguf(const char* stem) {
    const char* dir = std::getenv("TMPDIR");
    std::string d = (dir && *dir) ? std::string(dir) : std::string("/tmp");
    if (!d.empty() && d.back() == '/')
        d.pop_back();
    return d + "/crispasr-test-" + stem + ".gguf";
}

// A metadata-only GGUF with the converter's language list (Multilingual-v2
// order, abbreviated) — or without it, like a v3 / v4 file.
std::string write_gigaam_lang_gguf(const char* stem, bool with_langs) {
    const std::string path = gigaam_temp_gguf(stem);
    gguf_context* ctx = gguf_init_empty();
    REQUIRE(ctx != nullptr);
    gguf_set_val_str(ctx, "general.architecture", "gigaam");
    if (with_langs) {
        const char* codes[] = {"ru", "en", "kk", "be", "fr", "es", "de", "pt", "uz"};
        gguf_set_arr_str(ctx, "gigaam.lang.codes", codes, sizeof(codes) / sizeof(codes[0]));
        gguf_set_val_str(ctx, "gigaam.lang.default", "auto");
    }
    REQUIRE(gguf_write_to_file(ctx, path.c_str(), /*only_meta=*/true));
    gguf_free(ctx);
    return path;
}

} // namespace

TEST_CASE("gigaam_check_language_file: v3 / v4 metadata has no language list", "[unit][gigaam]") {
    const std::string path = write_gigaam_lang_gguf("gigaam-nolang", false);
    CHECK(gigaam_check_language_file(path.c_str(), "ru") == -1);
    CHECK(gigaam_check_language_file(path.c_str(), "xx") == -1);
    std::remove(path.c_str());
}

TEST_CASE("gigaam_check_language_file: Multilingual-v2 hint grammar", "[unit][gigaam]") {
    const std::string path = write_gigaam_lang_gguf("gigaam-langs", true);
    const char* p = path.c_str();

    SECTION("auto, empty and single languages") {
        CHECK(gigaam_check_language_file(p, nullptr) == 1);
        CHECK(gigaam_check_language_file(p, "") == 1);
        CHECK(gigaam_check_language_file(p, "auto") == 1);
        CHECK(gigaam_check_language_file(p, "ru") == 1);
        CHECK(gigaam_check_language_file(p, "DE") == 1);
        CHECK(gigaam_check_language_file(p, " en ") == 1);
    }
    SECTION("kz is the checkpoint's alias of kk") {
        CHECK(gigaam_check_language_file(p, "kz") == 1);
        CHECK(gigaam_check_language_file(p, "kk-kz") == 1);
    }
    SECTION("mixtures of checkpoint languages") {
        CHECK(gigaam_check_language_file(p, "ru-en") == 1);
        CHECK(gigaam_check_language_file(p, "ru-en-de") == 1);
        CHECK(gigaam_check_language_file(p, "ru-ru") == 1);
        CHECK(gigaam_check_language_file(p, "auto-en") == 1);
    }
    SECTION("a trailing region subtag that is not a language is dropped") {
        CHECK(gigaam_check_language_file(p, "en-US") == 1);
        CHECK(gigaam_check_language_file(p, "pt-BR") == 1);
        CHECK(gigaam_check_language_file(p, "es-419") == 1);
        // `be` is Belarusian here, so fr-be stays a valid mixture
        CHECK(gigaam_check_language_file(p, "fr-be") == 1);
    }
    SECTION("unknown languages and malformed hints are rejected") {
        CHECK(gigaam_check_language_file(p, "ja") == 0);
        CHECK(gigaam_check_language_file(p, "ja-JP") == 0);  // a region never rescues an unknown first part
        CHECK(gigaam_check_language_file(p, "US") == 0);     // a region shape in first position is not dropped
        CHECK(gigaam_check_language_file(p, "en-xyz") == 0); // three letters is not a region subtag
        CHECK(gigaam_check_language_file(p, "en-12") == 0);  // nor two digits
        CHECK(gigaam_check_language_file(p, "ru--en") == 0);
        CHECK(gigaam_check_language_file(p, "-en") == 0);
        CHECK(gigaam_check_language_file(p, "ru-") == 0);
        CHECK(gigaam_check_language_file(p, "german") == 0);
    }
    std::remove(path.c_str());
}
