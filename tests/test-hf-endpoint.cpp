// test-hf-endpoint.cpp — HF_ENDPOINT mirror rewrite and HF_TOKEN policy for
// automatic downloads (core/hf_endpoint.h, issue #648). The token cases carry
// the weight: a mirror is a third party and must not receive HF_TOKEN unless
// the user opted in.

#include <catch2/catch_test_macros.hpp>

#include "core/hf_endpoint.h"

using core_hf_endpoint::normalize_endpoint;
using core_hf_endpoint::resolve;
using core_hf_endpoint::url_host;

static const char* kModel = "https://huggingface.co/cstr/whisper-ggml/resolve/main/ggml-base.bin";

TEST_CASE("no HF_ENDPOINT leaves the URL alone and keeps the token for huggingface.co", "[hf-endpoint]") {
    for (const char* env : {(const char*)nullptr, "", "   "}) {
        const auto r = resolve(kModel, env, nullptr);
        REQUIRE(r.url == kModel);
        REQUIRE_FALSE(r.rewritten);
        REQUIRE(r.may_send_token);
    }
}

TEST_CASE("HF_ENDPOINT rewrites huggingface.co URLs, with or without trailing slash", "[hf-endpoint]") {
    const std::string want = "https://hf-mirror.com/cstr/whisper-ggml/resolve/main/ggml-base.bin";
    for (const char* env :
         {"https://hf-mirror.com", "https://hf-mirror.com/", "https://hf-mirror.com///", " https://hf-mirror.com/\n"}) {
        const auto r = resolve(kModel, env, nullptr);
        REQUIRE(r.url == want);
        REQUIRE(r.rewritten);
    }
}

TEST_CASE("HF_ENDPOINT keeps a path prefix and port on the mirror", "[hf-endpoint]") {
    const auto r = resolve(kModel, "http://localhost:8080/hf/", nullptr);
    REQUIRE(r.url == "http://localhost:8080/hf/cstr/whisper-ggml/resolve/main/ggml-base.bin");
    REQUIRE(r.rewritten);
    REQUIRE_FALSE(r.may_send_token);
}

TEST_CASE("non-Hugging-Face URLs are never rewritten", "[hf-endpoint]") {
    for (const char* u : {"https://github.com/CrispStrobe/CrispASR/releases/download/v1/x.bin",
                          "http://huggingface.co/cstr/x/resolve/main/y.gguf",   // only https is rewritten
                          "https://huggingface.com/cstr/x/resolve/main/y.gguf", // different host
                          "https://huggingface.co.evil.example/x", "https://cdn-lfs.huggingface.co/x"}) {
        const auto r = resolve(u, "https://hf-mirror.com", "1");
        REQUIRE(r.url == u);
        REQUIRE_FALSE(r.rewritten);
    }
}

TEST_CASE("an invalid HF_ENDPOINT is ignored rather than producing a broken URL", "[hf-endpoint]") {
    for (const char* env : {"hf-mirror.com", "ftp://hf-mirror.com", "https://", "https:///path"}) {
        REQUIRE(normalize_endpoint(env).empty());
        const auto r = resolve(kModel, env, nullptr);
        REQUIRE(r.url == kModel);
        REQUIRE_FALSE(r.rewritten);
        REQUIRE(r.may_send_token);
    }
}

TEST_CASE("the HF token is withheld from a mirror unless explicitly opted in", "[hf-endpoint]") {
    REQUIRE_FALSE(resolve(kModel, "https://hf-mirror.com", nullptr).may_send_token);
    REQUIRE_FALSE(resolve(kModel, "https://hf-mirror.com", "").may_send_token);
    REQUIRE_FALSE(resolve(kModel, "https://hf-mirror.com", "0").may_send_token);
    REQUIRE_FALSE(resolve(kModel, "https://hf-mirror.com", "true").may_send_token);
    REQUIRE(resolve(kModel, "https://hf-mirror.com", "1").may_send_token);
}

TEST_CASE("the HF token never goes to unrelated hosts, opt-in or not", "[hf-endpoint]") {
    const char* gh = "https://github.com/CrispStrobe/CrispASR/releases/download/v1/x.bin";
    REQUIRE_FALSE(resolve(gh, nullptr, nullptr).may_send_token);
    REQUIRE_FALSE(resolve(gh, "https://hf-mirror.com", "1").may_send_token);
    REQUIRE_FALSE(resolve("https://huggingface.co.evil.example/x", nullptr, "1").may_send_token);
    REQUIRE_FALSE(resolve("https://huggingface.co@evil.example/x", nullptr, "1").may_send_token);
    REQUIRE_FALSE(resolve("http://huggingface.co/x", nullptr, nullptr).may_send_token); // plaintext
}

TEST_CASE("HF_ENDPOINT pointing at huggingface.co itself is a no-op for the token", "[hf-endpoint]") {
    const auto r = resolve(kModel, "https://huggingface.co/", nullptr);
    REQUIRE(r.url == kModel);
    REQUIRE_FALSE(r.rewritten);
    REQUIRE(r.may_send_token);
}

TEST_CASE("url_host strips scheme, userinfo, port and case", "[hf-endpoint]") {
    REQUIRE(url_host("https://HuggingFace.co/x") == "huggingface.co");
    REQUIRE(url_host("https://user:pw@hf-mirror.com:443/x?y#z") == "hf-mirror.com");
    REQUIRE(url_host("https://huggingface.co@evil.example/x") == "evil.example");
    REQUIRE(url_host("https://huggingface.co?x=1") == "huggingface.co");
    REQUIRE(url_host("http://[::1]:8080/x") == "[::1]");
    REQUIRE(url_host("no-scheme/x").empty());
}
