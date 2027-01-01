// crispasr_translate_llm.h — the translation chat LLMs (Hy-MT2, Hy-MT3,
// Index-Translate, PLaMo 3 Translate): their registry names, and the
// instruction each was trained on. Header-only and weight-free so the exact
// wording is unit-tested (tests/test-translate-llm-prompt.cpp). PLaMo's own
// prompt format is in crispasr_plamo_translate.h.
#pragma once

#include <cctype>
#include <string>

namespace crispasr_translate_llm {

// The names `--translate-model` takes for these models: rows of the registry
// (src/crispasr_model_registry.cpp).
inline bool is_registry_name(const std::string& name) {
    static const char* const kNames[] = {
        "hy-mt2", "hy-mt3", "hy-mt3-7b", "hy-mt3-30b-a3b", "index-translate", "plamo-3-translate",
    };
    for (const char* n : kNames)
        if (name == n)
            return true;
    return false;
}

inline void replace_all(std::string& s, const std::string& from, const std::string& to) {
    for (size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size())
        s.replace(p, from.size(), to);
}

// English name of a language code (these models are instructed in words:
// "… into German"). Covers the 102 languages of Hy-MT3's model card, with its
// spellings. Unknown codes pass through, so `--tr-tl Catalan` works for
// anything the model knows.
//
// Kazakh and Mongolian: the bare codes give the plain names, which is what
// Hy-MT2's card and other models use. Hy-MT3's card names the scripts instead
// and gives `kk` / `mn` to the Arabic-script / traditional-script variants;
// lang_name_hy_mt3() reads the bare ISO codes as the Cyrillic ones. A script
// subtag (`kk-Arab`, `mn-Mong`) selects the variant for every model.
//
// Traditional Chinese carries its own name as a hint: told just "Traditional
// Chinese", as the card has it, Hy-MT3-1.8B Q4_K_M answered 5 of 12 test
// sentences in Thai or Japanese (upstream llama.cpp alike); with the hint, 12
// of 12 were Traditional Chinese.
inline std::string lang_name(const std::string& code_in) {
    static const char* const kNames[][2] = {
        // Hy-MT2 and Hy-MT3
        {"zh", "Chinese"},
        {"en", "English"},
        {"fr", "French"},
        {"pt", "Portuguese"},
        {"es", "Spanish"},
        {"ja", "Japanese"},
        {"tr", "Turkish"},
        {"ru", "Russian"},
        {"ar", "Arabic"},
        {"ko", "Korean"},
        {"th", "Thai"},
        {"it", "Italian"},
        {"de", "German"},
        {"vi", "Vietnamese"},
        {"ms", "Malay"},
        {"id", "Indonesian"},
        {"tl", "Filipino"},
        {"fil", "Filipino"},
        {"hi", "Hindi"},
        {"zh-tr", "Traditional Chinese (繁體中文)"}, // the card's abbreviation
        {"zh-tw", "Traditional Chinese (繁體中文)"},
        {"zh-hk", "Traditional Chinese (繁體中文)"},
        {"zh-hant", "Traditional Chinese (繁體中文)"},
        {"zh-cn", "Chinese"},
        {"zh-hans", "Chinese"},
        {"pl", "Polish"},
        {"cs", "Czech"},
        {"nl", "Dutch"},
        {"km", "Khmer"},
        {"my", "Burmese"},
        {"fa", "Persian"},
        {"gu", "Gujarati"},
        {"ur", "Urdu"},
        {"te", "Telugu"},
        {"mr", "Marathi"},
        {"he", "Hebrew"},
        {"bn", "Bengali"},
        {"ta", "Tamil"},
        {"uk", "Ukrainian"},
        {"bo", "Tibetan"},
        {"yue", "Cantonese"},
        {"ug", "Uyghur"},
        {"kk-arab", "Arabic Kazakh"},
        {"mn-mong", "Traditional Mongolian"},
        // new in Hy-MT3
        {"el", "Greek"},
        {"ro", "Romanian"},
        {"hu", "Hungarian"},
        {"bg", "Bulgarian"},
        {"sr", "Serbian"},
        {"hr", "Croatian"},
        {"sk", "Slovak"},
        {"sl", "Slovenian"},
        {"sq", "Albanian"},
        {"mk", "Macedonian"},
        {"be", "Belarusian"},
        {"lt", "Lithuanian"},
        {"lv", "Latvian"},
        {"et", "Estonian"},
        {"fi", "Finnish"},
        {"sv", "Swedish"},
        {"da", "Danish"},
        {"nb", "Norwegian"},
        {"no", "Norwegian"},
        {"nn", "Norwegian Nynorsk"},
        {"is", "Icelandic"},
        {"ga", "Irish"},
        {"gd", "Scottish Gaelic"},
        {"cy", "Welsh"},
        {"ca", "Catalan"},
        {"gl", "Galician"},
        {"eu", "Basque"},
        {"af", "Afrikaans"},
        {"lb", "Luxembourgish"},
        {"mt", "Maltese"},
        {"eo", "Esperanto"},
        {"yi", "Yiddish"},
        {"hy", "Armenian"},
        {"ka", "Georgian"},
        {"az", "Azerbaijani"},
        {"uz", "Uzbek"},
        {"ky", "Kyrgyz"},
        {"tk", "Turkmen"},
        {"tg", "Tajik"},
        {"tt", "Tatar"},
        {"ba", "Bashkir"},
        {"ku", "Kurdish"},
        {"ckb", "Central Kurdish"},
        {"ps", "Pashto"},
        {"ne", "Nepali"},
        {"si", "Sinhala"},
        {"pa", "Punjabi"},
        {"sd", "Sindhi"},
        {"as", "Assamese"},
        {"or", "Odia"},
        {"kn", "Kannada"},
        {"ml", "Malayalam"},
        {"sa", "Sanskrit"},
        {"lo", "Lao"},
        {"jv", "Javanese"},
        {"su", "Sundanese"},
        {"ceb", "Cebuano"},
        {"war", "Waray"},
        {"sw", "Swahili"},
        {"am", "Amharic"},
        {"so", "Somali"},
        {"mg", "Malagasy"},
        {"ht", "Haitian Creole"},
        {"kk", "Kazakh"},
        {"kk-cyrl", "Cyrillic Kazakh"},
        {"mn", "Mongolian"},
        {"mn-cyrl", "Cyrillic Mongolian"},
    };
    std::string code = code_in;
    for (auto& ch : code)
        ch = ch == '_' ? '-' : (char)std::tolower((unsigned char)ch);
    for (const auto& n : kNames)
        if (code == n[0])
            return n[1];
    return code_in;
}

// The same for Hy-MT3, which tells the scripts of Kazakh and Mongolian apart.
inline std::string lang_name_hy_mt3(const std::string& code) {
    const std::string name = lang_name(code);
    return name == "Kazakh" || name == "Mongolian" ? "Cyrillic " + name : name;
}

// Chinese language names, for translators instructed in Chinese.
inline std::string lang_name_zh(const std::string& code) {
    static const char* const kNames[][2] = {
        {"en", "英语"},       {"de", "德语"},     {"fr", "法语"},     {"es", "西班牙语"}, {"it", "意大利语"},
        {"pt", "葡萄牙语"},   {"nl", "荷兰语"},   {"pl", "波兰语"},   {"cs", "捷克语"},   {"ru", "俄语"},
        {"uk", "乌克兰语"},   {"tr", "土耳其语"}, {"ar", "阿拉伯语"}, {"hi", "印地语"},   {"zh", "中文"},
        {"ja", "日语"},       {"ko", "韩语"},     {"vi", "越南语"},   {"th", "泰语"},     {"id", "印尼语"},
        {"sv", "瑞典语"},     {"da", "丹麦语"},   {"fi", "芬兰语"},   {"el", "希腊语"},   {"hu", "匈牙利语"},
        {"ro", "罗马尼亚语"},
    };
    for (const auto& n : kNames)
        if (code == n[0])
            return n[1];
    return lang_name(code);
}

// The preset for a model by its file name; Hy-MT's where nothing matches.
inline std::string preset_for_model(const std::string& model) {
    std::string lower = model;
    for (auto& ch : lower)
        ch = (char)std::tolower((unsigned char)ch);
    return lower.find("index-translate") != std::string::npos ? "index-translate"
           : lower.find("plamo") != std::string::npos         ? "plamo"
           : lower.find("hy-mt3") != std::string::npos        ? "hy-mt3"
                                                              : "hy-mt2";
}

// A local PLaMo GGUF is a standalone translator even without an explicit
// LLM backend. Use the basename so a folder name cannot change the route.
inline bool is_standalone_text_model(const std::string& model, const std::string& backend) {
    if (is_registry_name(model) || backend == "llm" || backend == "chat")
        return true;
    if (!backend.empty())
        return false;
    const auto slash = model.find_last_of("/\\");
    const auto name = model.substr(slash == std::string::npos ? 0 : slash + 1);
    return preset_for_model(name) == "plamo";
}

// The user message for `preset` ("hy-mt2", "hy-mt3", "index-translate", or a
// template with {src} {tgt} {text}, "\\n" = newline), languages filled in and
// {text} left for the caller.
inline std::string instruction(const std::string& preset, const std::string& src, const std::string& tgt) {
    std::string prompt = preset;
    if (preset == "hy-mt2" || preset == "hy-mt3") {
        // Both generations' cards give this default-translation prompt.
        prompt = "Translate the following text into {tgt}. Note that you should only output the "
                 "translated result without any additional explanation:\n\n{text}";
        replace_all(prompt, "{tgt}", preset == "hy-mt3" ? lang_name_hy_mt3(tgt) : lang_name(tgt));
    } else if (preset == "index-translate") {
        // Index-Translate is instructed in Chinese, with Chinese language names.
        prompt = "请将以下{src}文本翻译为{tgt}，直接输出翻译结果，不要进行任何解释。\n\n{text}";
        replace_all(prompt, "{src}", lang_name_zh(src));
        replace_all(prompt, "{tgt}", lang_name_zh(tgt));
    } else {
        replace_all(prompt, "\\n", "\n");
        replace_all(prompt, "{src}", lang_name(src));
        replace_all(prompt, "{tgt}", lang_name(tgt));
    }
    return prompt;
}

} // namespace crispasr_translate_llm
