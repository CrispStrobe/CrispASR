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
//
// The card's optional elements (chat_template.jinja kwargs `context`,
// `glossary`, `form`, plus source/translation history as alternating
// user/assistant messages) go in this order:
//
//   dataset, context, history (input, output)*, glossary, input, output[form]
//
//   <|plamo:tag|>context<|plamo:msg|>{context}                     (if non-empty)
//   <|plamo:tag|>input[lang]<|plamo:msg|>{src_i}<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{tgt}<|plamo:msg|>{tr_i}
//   <|plamo:tag|>glossary(<|plamo:index|>{term}<|plamo:item|>{translation})+  (if any)
//   ... <|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ja<|plamo:key|>form<|plamo:val|>{plain|polite}<|plamo:msg|>
//
// (chat_template.jinja lines 83-112; card "PFML3 Prompt Format" and
// "Translation Options"). `form` needs target `ja` (template line 67).
#pragma once

#include <cctype>
#include <string>
#include <utility>
#include <vector>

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

// One glossary term: how `source` is to be translated (`target`).
struct glossary_entry {
    std::string source;
    std::string target;
};

// The model card's optional translation options. All empty = the plain prompt.
struct options {
    // Reference text for the whole request (the surrounding text, the
    // situation). Placed right after `dataset`; omitted when empty, as the
    // template does (`{% if context %}`). Whitespace is kept.
    std::string context;
    // Terms for the current text, in order; placed right before its input.
    std::vector<glossary_entry> glossary;
    // "" (unset), "plain" (da/dearu) or "polite" (desu/masu). Target `ja` only.
    std::string form;
    // Earlier (source text, translation) pairs, oldest first.
    std::vector<std::pair<std::string, std::string>> history;

    bool empty() const { return context.empty() && glossary.empty() && form.empty() && history.empty(); }
};

// Checks what the chat template refuses (raise_exception): a `form` other
// than plain/polite or with a target other than `ja` (Easy Japanese
// included), and a glossary term that is empty or only whitespace. `tgt` is
// a CrispASR code, mapped with lang_code(). Returns "" when valid.
inline std::string validate(const options& o, const std::string& tgt) {
    if (!o.form.empty()) {
        if (o.form != "plain" && o.form != "polite")
            return "the style must be plain or polite, not '" + o.form + "'";
        if (lang_code(tgt) != "ja")
            return "a plain/polite style needs the target language ja (PLaMo 3 Translate only styles Japanese), not '" +
                   tgt + "'";
    }
    auto blank = [](const std::string& t) { return t.find_first_not_of(" \t\r\n\v\f") == std::string::npos; };
    for (size_t i = 0; i < o.glossary.size(); i++)
        if (blank(o.glossary[i].source) || blank(o.glossary[i].target))
            return "glossary entry " + std::to_string(i + 1) + " has an empty term or translation";
    return std::string();
}

// The PFML3 prompt for translating `text` into `tgt`. `src` may be empty or
// "auto" (no source language given). Codes are mapped with lang_code().
// Whitespace in `text` (and in every option) is kept as is, as the chat
// template does. Markup in any of them is broken up with escape_text(); the
// template would refuse it instead. `o` is not validated here (validate()).
inline std::string translate_prompt(const std::string& text, const std::string& src, const std::string& tgt,
                                    const options& o) {
    const std::string s = lang_code(src);
    const std::string t = lang_code(tgt);
    std::string input_tag = "<|plamo:tag|>input";
    if (!s.empty())
        input_tag += "<|plamo:key|>lang<|plamo:val|>" + s;
    const std::string output_tag = "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>" + t;

    std::string p = "<|plamo:tag|>dataset<|plamo:msg|>translation";
    if (!o.context.empty())
        p += "<|plamo:tag|>context<|plamo:msg|>" + escape_text(o.context);
    for (const auto& h : o.history) {
        p += input_tag + "<|plamo:msg|>" + escape_text(h.first);
        p += output_tag + "<|plamo:msg|>" + escape_text(h.second);
    }
    if (!o.glossary.empty()) {
        p += "<|plamo:tag|>glossary";
        for (const auto& g : o.glossary)
            p += "<|plamo:index|>" + escape_text(g.source) + "<|plamo:item|>" + escape_text(g.target);
    }
    p += input_tag + "<|plamo:msg|>" + escape_text(text);
    p += output_tag;
    if (!o.form.empty())
        p += "<|plamo:key|>form<|plamo:val|>" + o.form;
    p += "<|plamo:msg|>";
    return p;
}

inline std::string translate_prompt(const std::string& text, const std::string& src, const std::string& tgt) {
    return translate_prompt(text, src, tgt, options());
}

// ---- option files (--translate-glossary FILE, --translate-context @FILE) ----

// A context file's text: without a leading UTF-8 BOM and without the line
// breaks that end the file (an editor's final newline is not context).
// Everything else, inner line breaks included, is kept.
inline std::string context_from_file(const std::string& content) {
    std::string s = content;
    if (s.compare(0, 3, "\xEF\xBB\xBF") == 0)
        s.erase(0, 3);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r'))
        s.pop_back();
    return s;
}

// A glossary file, one term per line:
//
//   source<TAB>translation      (TSV: exactly two columns)
//   source = translation        (no tab on the line: split at the first '=')
//
// Spaces and tabs around each side are trimmed. Blank lines and lines whose
// first non-blank character is '#' are skipped; a leading UTF-8 BOM and CRLF
// line ends are accepted. A line with no separator, a third TSV column or an
// empty side is an error ("line N: ..."), as is a file with no terms.
inline bool parse_glossary(const std::string& content, std::vector<glossary_entry>& out, std::string& error) {
    auto trim = [](const std::string& x) {
        const size_t b = x.find_first_not_of(" \t");
        if (b == std::string::npos)
            return std::string();
        const size_t e = x.find_last_not_of(" \t");
        return x.substr(b, e - b + 1);
    };
    out.clear();
    size_t pos = content.compare(0, 3, "\xEF\xBB\xBF") == 0 ? 3 : 0;
    for (int line_no = 1; pos <= content.size(); line_no++) {
        size_t nl = content.find('\n', pos);
        if (nl == std::string::npos)
            nl = content.size();
        std::string line = content.substr(pos, nl - pos);
        pos = nl + 1;
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        const std::string t = trim(line);
        if (t.empty() || t[0] == '#')
            continue;
        const std::string where = "line " + std::to_string(line_no) + ": ";
        glossary_entry g;
        const size_t tab = line.find('\t', line.find_first_not_of(" \t"));
        if (tab != std::string::npos) {
            // Trailing tabs are tolerated; a third non-empty column is not.
            g.target = trim(line.substr(tab + 1));
            if (g.target.find('\t') != std::string::npos) {
                error = where + "more than two tab-separated columns";
                return false;
            }
            g.source = trim(line.substr(0, tab));
        } else {
            const size_t eq = line.find('=');
            if (eq == std::string::npos) {
                error = where + "expected 'term<TAB>translation' or 'term = translation'";
                return false;
            }
            g.source = trim(line.substr(0, eq));
            g.target = trim(line.substr(eq + 1));
        }
        if (g.source.empty() || g.target.empty()) {
            error = where + "empty term or translation";
            return false;
        }
        out.push_back(std::move(g));
    }
    if (out.empty()) {
        error = "no glossary terms";
        return false;
    }
    return true;
}

} // namespace crispasr_plamo
