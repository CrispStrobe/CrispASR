// crispasr_plamo_translate.h — PLaMo 3 Translate (pfnet/plamo-3-translate-*)
// prompt builder, PFML3 format (#745). Header-only and weight-free so the
// exact prompt strings are unit-tested (tests/test-plamo-translate-prompt.cpp).
//
// Source of truth: the model card's "PFML3 Prompt Format" section and the
// repository's chat_template.jinja (pfnet/plamo-3-translate-0.8b). For one
// text the template renders
//
//   <|plamo:bos|><|plamo:tag|>dataset<|plamo:msg|>translation
//   <|plamo:tag|>input[<|plamo:key|>lang<|plamo:val|>{src}]<|plamo:msg|>{text}
//   <|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{tgt}<|plamo:msg|>
//
// with no line breaks (they are added above for reading only). The BOS is not
// written here: the runtime adds it, because the GGUF sets add_bos_token. The
// model ends a translation with <|plamo:tag|> (the GGUF's EOT) or
// <|plamo:bos|> (its EOS), both end-of-generation tokens in the runtime.
//
// Language codes are PFML3's: lowercase ISO 639 codes, `zh-hans` / `zh-hant`
// for Chinese, `ja-easy` for Easy Japanese; no region subtags.
#pragma once

#include <cctype>
#include <string>

namespace crispasr_plamo {

// The 53 languages of the model card's "Supported Languages" table, plus
// `ja-easy`, which the chat template accepts as a target.
inline bool lang_supported(const std::string& code) {
    static const char* const kCodes[] = {
        "ja", "en", "zh-hans", "zh-hant", "ko", "ar", "az", "be", "bg", "bn", "ca", "ceb",     "de", "es",
        "et", "eu", "fa",      "fr",      "gu", "he", "hi", "hr", "hu", "hy", "id", "it",      "jv", "ka",
        "kk", "km", "lt",      "lv",      "ml", "mr", "ms", "my", "ne", "nl", "pa", "pl",      "ru", "si",
        "sk", "sl", "sr",      "sw",      "ta", "te", "th", "tl", "ur", "uz", "vi", "ja-easy",
    };
    for (const char* c : kCodes)
        if (code == c)
            return true;
    return false;
}

// A CrispASR language code (`de`, `zh`, `zh-TW`, `pt_BR`, …) as a PFML3 code.
// Empty or `auto` gives "" (= let the model detect the source language).
inline std::string lang_code(const std::string& code_in) {
    std::string code;
    for (char ch : code_in)
        code += ch == '_' ? '-' : (char)tolower((unsigned char)ch);
    if (code.empty() || code == "auto")
        return std::string();
    if (code == "ja(easy)")
        return "ja-easy";
    // Chinese: PFML3 names the script, not the region.
    if (code == "zh" || code == "cmn" || code == "zh-cn" || code == "zh-sg" || code.rfind("zh-hans", 0) == 0)
        return "zh-hans";
    if (code == "zh-tw" || code == "zh-hk" || code == "zh-mo" || code.rfind("zh-hant", 0) == 0)
        return "zh-hant";
    // Deprecated ISO 639-1 codes and the Filipino/Tagalog alias.
    if (code == "iw")
        return "he";
    if (code == "in")
        return "id";
    if (code == "jw")
        return "jv";
    if (code == "fil")
        return "tl";
    // Drop a region subtag (`pt-br` -> `pt`); keep a 4-letter one (`ja-easy`),
    // which is the only second part the chat template accepts.
    const size_t dash = code.find('-');
    if (dash != std::string::npos && code.size() - dash - 1 != 4)
        code.resize(dash);
    return code;
}

// Text as it may stand in a PFML3 body. The chat template refuses any text
// containing `<|plamo:` (a reserved PFML token prefix); here such a sequence
// is broken up with a space instead, so source text can never inject a
// control token into the prompt (the runtime parses special tokens).
inline std::string escape_text(const std::string& text) {
    static const std::string kReserved = "<|plamo:";
    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    for (size_t hit; (hit = text.find(kReserved, pos)) != std::string::npos; pos = hit + 2) {
        out.append(text, pos, hit + 2 - pos); // up to and including "<|"
        out += ' ';
    }
    out.append(text, pos, std::string::npos);
    return out;
}

// The PFML3 prompt for translating `text` into `tgt`. `src` may be empty or
// "auto" (no source language given). Codes are mapped with lang_code().
// Whitespace in `text` is kept as is, as the chat template does.
inline std::string translate_prompt(const std::string& text, const std::string& src, const std::string& tgt) {
    const std::string s = lang_code(src);
    std::string p = "<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input";
    if (!s.empty())
        p += "<|plamo:key|>lang<|plamo:val|>" + s;
    p += "<|plamo:msg|>" + escape_text(text);
    p += "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>" + lang_code(tgt) + "<|plamo:msg|>";
    return p;
}

} // namespace crispasr_plamo
