// The translation chat LLMs' names and instructions
// (examples/cli/crispasr_translate_llm.h), and how the vendored llama.cpp
// renders the Hy-MT3 chat templates. No weights.

#include <catch2/catch_test_macros.hpp>

#include "crispasr_model_registry.h"
#include "crispasr_translate_llm.h"
#include "llama.h"

#include <set>
#include <string>
#include <vector>

namespace tl = crispasr_translate_llm;

TEST_CASE("translate-llm: every name resolves to its publisher's GGUF", "[unit][translate-llm]") {
    const char* const rows[][2] = {
        {"hy-mt2", "huggingface.co/tencent/Hy-MT2-1.8B-GGUF/resolve/main/Hy-MT2-1.8B-Q4_K_M.gguf"},
        {"hy-mt3", "huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf"},
        {"hy-mt3-7b", "huggingface.co/tencent/Hy-MT3-7B-GGUF/resolve/main/Hy-MT3-7B-Q4_K_M.gguf"},
        {"hy-mt3-30b-a3b", "huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF/resolve/main/Hy-MT3-30B-A3B-Q4_K_M.gguf"},
        {"index-translate", "huggingface.co/IndexTeam/Index-Translate-2B-GGUF/"},
        {"plamo-3-translate", "huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF/"},
    };
    for (const auto& r : rows) {
        INFO(r[0]);
        REQUIRE(tl::is_registry_name(r[0]));
        CrispasrRegistryEntry e;
        REQUIRE(crispasr_registry_lookup(r[0], e));
        REQUIRE(e.url.find(r[1]) != std::string::npos);
        // Apache-2.0 models carry no licence gate and stay available under
        // CRISPASR_COMMERCIAL_ONLY=1, which refuses a row without a licence.
        // PLaMo's is tested in test-registry.
        if (std::string(r[0]) != "plamo-3-translate") {
            REQUIRE(e.license.rfind("Apache-2.0", 0) == 0);
            REQUIRE(crispasr_license_is_commercial_safe(e.license));
            REQUIRE_FALSE(crispasr_license_requires_acceptance(e.license));
        }
    }
    REQUIRE_FALSE(tl::is_registry_name("m2m100"));
    REQUIRE_FALSE(tl::is_registry_name("Hy-MT3-1.8B-Q4_K_M.gguf"));
    REQUIRE_FALSE(tl::is_registry_name(""));
}

TEST_CASE("translate-llm: Hy-MT2 and Hy-MT3 share the model cards' instruction", "[unit][translate-llm]") {
    const std::string want = "Translate the following text into German. Note that you should only output the "
                             "translated result without any additional explanation:\n\n{text}";
    REQUIRE(tl::instruction("hy-mt2", "en", "de") == want);
    REQUIRE(tl::instruction("hy-mt3", "en", "de") == want);
    for (const char* f : {"hy-mt3", "/m/Hy-MT3-1.8B-Q4_K_M.gguf", "/m/Hy-MT3-7B-IQ2.gguf",
                          "/m/Hy-MT3-30B-A3B-Q8_0.gguf", "/m/Hy-MT2-1.8B-Q4_K_M.gguf"})
        REQUIRE(tl::instruction(tl::preset_for_model(f), "en", "de") == want);
}

TEST_CASE("translate-llm: other presets and templates", "[unit][translate-llm]") {
    REQUIRE(tl::preset_for_model("/m/Index-Translate-2B.Q4_K_M.gguf") == "index-translate");
    REQUIRE(tl::preset_for_model("/m/plamo-3-translate-0.8b-Q4_K_M.gguf") == "plamo");
    REQUIRE(tl::instruction("index-translate", "de", "en") ==
            "请将以下德语文本翻译为英语，直接输出翻译结果，不要进行任何解释。\n\n{text}");
    REQUIRE(tl::instruction("From {src} to {tgt}:\\n{text}", "cy", "yue") == "From Welsh to Cantonese:\n{text}");
}

TEST_CASE("translate-llm: Hy-MT3's languages by code", "[unit][translate-llm]") {
    // The model card's abbreviations, except its script-specific kk / mn / zh-TR.
    const char* const codes[] = {
        "zh", "en", "fr", "pt", "es", "ja",  "tr",  "ru", "ar",  "ko", "th", "it", "de", "vi", "ms", "id", "tl",
        "hi", "pl", "cs", "nl", "km", "my",  "fa",  "gu", "ur",  "te", "mr", "he", "bn", "ta", "uk", "bo", "yue",
        "ug", "el", "ro", "hu", "bg", "sr",  "hr",  "sk", "sl",  "sq", "mk", "be", "lt", "lv", "et", "fi", "sv",
        "da", "nb", "nn", "is", "ga", "gd",  "cy",  "ca", "gl",  "eu", "af", "lb", "mt", "eo", "yi", "hy", "ka",
        "az", "uz", "ky", "tk", "tg", "tt",  "ba",  "ku", "ckb", "ps", "ne", "si", "pa", "sd", "as", "or", "kn",
        "ml", "sa", "lo", "jv", "su", "ceb", "war", "sw", "am",  "so", "mg", "ht",
    };
    std::set<std::string> names;
    for (const char* c : codes) {
        INFO(c);
        REQUIRE(tl::lang_name(c) != c);
        names.insert(tl::lang_name(c));
    }
    for (const char* c : {"zh-Hant", "kk-Arab", "kk-Cyrl", "mn-Mong", "mn-Cyrl"})
        names.insert(tl::lang_name(c));
    REQUIRE(names.size() == 102);

    REQUIRE(tl::lang_name("zh-TR") == "Traditional Chinese (繁體中文)");
    REQUIRE(tl::lang_name("zh_TW") == "Traditional Chinese (繁體中文)");
    REQUIRE(tl::lang_name("no") == "Norwegian");
    // Bare ISO codes: plain names, except for Hy-MT3, which names the script.
    REQUIRE(tl::lang_name("kk") == "Kazakh");
    REQUIRE(tl::lang_name("mn") == "Mongolian");
    REQUIRE(tl::lang_name_hy_mt3("kk") == "Cyrillic Kazakh");
    REQUIRE(tl::lang_name_hy_mt3("mn") == "Cyrillic Mongolian");
    REQUIRE(tl::lang_name_hy_mt3("mn-Mong") == "Traditional Mongolian");
    REQUIRE(tl::instruction(tl::preset_for_model("/m/Hy-MT2-1.8B-Q4_K_M.gguf"), "en", "kk").find("into Kazakh.") !=
            std::string::npos);
    REQUIRE(
        tl::instruction(tl::preset_for_model("/m/Hy-MT3-7B-Q4_K_M.gguf"), "en", "kk").find("into Cyrillic Kazakh.") !=
        std::string::npos);
    // A name passes through as written.
    REQUIRE(tl::lang_name("Catalan") == "Catalan");
}

namespace {
std::string render(const char* tmpl, const std::vector<llama_chat_message>& chat) {
    std::vector<char> buf(4096);
    const int32_t n =
        llama_chat_apply_template(tmpl, chat.data(), chat.size(), /*add_ass=*/true, buf.data(), (int32_t)buf.size());
    return n < 0 ? "unsupported template" : std::string(buf.data(), (size_t)n);
}
} // namespace

TEST_CASE("translate-llm: the Hy-MT3 GGUFs' chat templates render", "[unit][translate-llm]") {
    // Excerpts of each GGUF's tokenizer.chat_template: the strings the
    // vendored detector matches on.
    const char* const k18B = "{% if messages[0]['role'] == 'system' %}<｜hy_begin▁of▁sentence｜>{{ system_message }}"
                             "<｜hy_place▁holder▁no▁3｜>{% endif %}<｜hy_User｜><｜hy_Assistant｜>";
    const char* const k7B = "{% set content = '<|startoftext|>' + content + '<|extra_4|>' %}<|extra_0|><|eos|>";
    const char* const k30B =
        "{%- set bos_token = '<｜hy_begin▁of▁sentence｜>' %}{%- set user_token = '<｜hy_User｜>' %}"
        "{%- set assistant_token = '<｜hy_Assistant｜>' %}{%- set eos_token = '<eos:6124c78e>' %}"
        "{%- set reasoning_mode_token = '<｜reasoning_mode｜>' %}{%- set think = '<think>' %}";
    const std::vector<llama_chat_message> one = {{"user", "Hi"}};
    // BOS: written by the 7B's renderer; for the other two crispasr_chat adds
    // it (prompt_prefix in src/chat.cpp).
    REQUIRE(render(k18B, one) == "<｜hy_User｜>Hi<｜hy_Assistant｜>");
    REQUIRE(render(k7B, one) == "<|startoftext|>Hi<|extra_0|>");
    REQUIRE(render(k30B, one) == "<｜reasoning_mode｜>reasoning_effort:no_think<｜hy_User｜>Hi"
                                 "<｜hy_Assistant｜><think></think>");
    // hy_v3 with a system message and an earlier turn.
    REQUIRE(render("hy-v3", {{"system", "S"}, {"user", "A"}, {"assistant", "B"}, {"user", "C"}}) ==
            "S<｜reasoning_mode｜>reasoning_effort:no_think<｜hy_User｜>A<｜hy_Assistant｜><think></think>B"
            "<eos:6124c78e><｜hy_User｜>C<｜hy_Assistant｜><think></think>");
}
