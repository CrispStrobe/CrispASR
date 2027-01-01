// core/ctc_script.h - greedy CTC decoding for a vocabulary with the letters of many scripts.
//
// A CTC model without a language, such as OmniASR, may waver between scripts: for "my fellow Americans" a frame gives
// "m" and the Arabic letter for m a fifth each, and the blank wins with a third although a letter was said. Whole
// sentences go missing that way, or change script in the middle (Hindi to Urdu). So one script is chosen for the whole
// text, by the letters the model is sure of and the language, if the caller knows it. Then a frame has a letter if that is
// likelier than none, and gets the best one of that script. Latin letters stay allowed next to other scripts, for names.
//
// Measured with OmniASR CTC 300M v2 on 12 recordings of FLEURS in each of eight languages: wrong characters in Hindi
// 15.0 -> 8.9 % with the language (13.9 % without), in the others between 0.3 points fewer and 0.3 more; jfk.wav 65 -> 11 %.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace core_ctc_script {

enum : int { COMMON = 0, LATIN = 1 };

// Number of the script of a letter; COMMON for digits, marks and signs that all scripts share.
inline int script_of(uint32_t c) {
    struct Range {
        uint32_t first, last;
        int script;
    };
    enum { GREEK = 2, CYRILLIC, ARMENIAN, HEBREW, ARABIC, GEORGIAN, HANGUL, ETHIOPIC, KHMER, EAST_ASIA };
    // Kana and Chinese characters are one script here, as Japanese needs both.
    static const Range ranges[] = {
        {0x0000, 0x0040, COMMON},    {0x0041, 0x005A, LATIN},       {0x005B, 0x0060, COMMON},
        {0x0061, 0x007A, LATIN},     {0x007B, 0x00BF, COMMON},      {0x00D7, 0x00D7, COMMON},
        {0x00F7, 0x00F7, COMMON},    {0x00C0, 0x02AF, LATIN},       {0x02B0, 0x036F, COMMON},
        {0x0370, 0x03FF, GREEK},     {0x0400, 0x052F, CYRILLIC},    {0x0530, 0x058F, ARMENIAN},
        {0x0590, 0x05FF, HEBREW},    {0x0600, 0x06FF, ARABIC},      {0x0750, 0x077F, ARABIC},
        {0x0870, 0x08FF, ARABIC},    {0x0964, 0x0965, COMMON},      {0x10A0, 0x10FF, GEORGIAN},
        {0x1100, 0x11FF, HANGUL},    {0x1200, 0x139F, ETHIOPIC},    {0x1780, 0x17FF, KHMER},
        {0x1AB0, 0x1AFF, COMMON},    {0x1C80, 0x1C8F, CYRILLIC},    {0x1C90, 0x1CBF, GEORGIAN},
        {0x1D00, 0x1DBF, LATIN},     {0x1DC0, 0x1DFF, COMMON},      {0x1E00, 0x1EFF, LATIN},
        {0x1F00, 0x1FFF, GREEK},     {0x2000, 0x2BFF, COMMON},      {0x2C60, 0x2C7F, LATIN},
        {0x2D00, 0x2D2F, GEORGIAN},  {0x2D80, 0x2DDF, ETHIOPIC},    {0x2DE0, 0x2DFF, CYRILLIC},
        {0x2E00, 0x2E7F, COMMON},    {0x3000, 0x3004, COMMON},      {0x3008, 0x3020, COMMON},
        {0x3130, 0x318F, HANGUL},    {0x2E80, 0x33FF, EAST_ASIA},   {0x3400, 0x4DBF, EAST_ASIA},
        {0x4E00, 0x9FFF, EAST_ASIA}, {0xA640, 0xA69F, CYRILLIC},    {0xA720, 0xA7FF, LATIN},
        {0xA960, 0xA97F, HANGUL},    {0xAB00, 0xAB2F, ETHIOPIC},    {0xAC00, 0xD7FF, HANGUL},
        {0xD800, 0xF8FF, COMMON},    {0xF900, 0xFAFF, EAST_ASIA},   {0xFB00, 0xFB06, LATIN},
        {0xFB13, 0xFB17, ARMENIAN},  {0xFB1D, 0xFB4F, HEBREW},      {0xFB50, 0xFDFF, ARABIC},
        {0xFE00, 0xFE6F, COMMON},    {0xFE70, 0xFEFE, ARABIC},      {0xFEFF, 0xFFFF, COMMON},
        {0x1F000, 0x1FFFF, COMMON},  {0x20000, 0x3FFFF, EAST_ASIA},
    };
    for (const Range& r : ranges)
        if (c >= r.first && c <= r.last)
            return r.script;
    return 0x100 + (int)(c >> 7); // Unicode gives most other scripts, such as those of India, 128 places each
}

// Script of the first letter of a UTF-8 piece that belongs to one
inline int script_of(const std::string& piece) {
    for (size_t i = 0; i < piece.size();) {
        const unsigned char b = (unsigned char)piece[i];
        const int len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 0;
        if (len == 0 || i + len > piece.size())
            return COMMON;
        uint32_t c = len == 1 ? b : b & (0xFFu >> (len + 1));
        for (int k = 1; k < len; k++)
            c = (c << 6) | ((unsigned char)piece[i + k] & 0x3F);
        if (const int s = script_of(c))
            return s;
        i += len;
    }
    return COMMON;
}

// Script of a language, from a code as "ru", "rus" or "rus_Cyrl"; -1 if the code is unknown or the language has several
inline int script_of_language(const std::string& code) {
    struct Entry {
        const char* codes; // each between spaces
        const char* letter;
    };
    static const Entry entries[] = {
        {" latn en eng de deu fr fra es spa it ita pt por nl nld pl pol cs ces sk slk sl slv hr hrv ro ron hu hun sv "
         "swe da "
         "dan no nb nob nn fi fin et est lv lav lt lit tr tur id ind ms vi vie ca cat eu gl is ga cy mt sq af sw ",
         "a"},
        {" cyrl ru rus uk ukr bg bul be bel mk mkd kk kaz ky kir tg tgk ", "\u0434"},
        {" grek el ell grc ", "\u03b4"},
        {" armn hy hye ", "\u0561"},
        {" hebr he heb iw yi ", "\u05d0"},
        {" arab ar ara arb fa fas ur urd ps pus ckb ug ", "\u0645"},
        {" deva hi hin mr mar ne nep npi sa san ", "\u0915"},
        {" beng bn ben as asm ", "\u0995"},
        {" guru pa pan ", "\u0a15"},
        {" gujr gu guj ", "\u0a95"},
        {" orya or ory ", "\u0b15"},
        {" taml ta tam ", "\u0b95"},
        {" telu te tel ", "\u0c15"},
        {" knda kn kan ", "\u0c95"},
        {" mlym ml mal ", "\u0d15"},
        {" sinh si sin ", "\u0d9a"},
        {" thai th tha ", "\u0e01"},
        {" laoo lo lao ", "\u0e81"},
        {" mymr my mya ", "\u1000"},
        {" geor ka kat ", "\u10d0"},
        {" ethi am amh ti tir ", "\u1200"},
        {" khmr km khm ", "\u1780"},
        {" hang kore ko kor ", "\uac00"},
        {" jpan hans hant hani ja jpn zh zho cmn yue ", "\u6f22"},
    };
    std::string c;
    for (const char x : code)
        c += x >= 'A' && x <= 'Z' ? (char)(x - 'A' + 'a') : x;
    const size_t cut = c.find_last_of("_-");
    // "rus_Cyrl": the script; "en-US": the language
    for (const std::string& part :
         {cut == std::string::npos ? c : c.substr(cut + 1), c.substr(0, c.find_first_of("_-"))}) {
        if (part.size() < 2 ||
            (cut != std::string::npos && part.size() < 4 && part != c.substr(0, c.find_first_of("_-"))))
            continue;
        for (const Entry& e : entries)
            if (std::string(e.codes).find(" " + part + " ") != std::string::npos)
                return script_of(std::string(e.letter));
    }
    return -1;
}

// Best token of each of the T frames of logits[t * V + v]. scripts: of each token, below 0 for those without text.
// language_script: of the language as the caller knows it, else -1. It counts unless hardly a letter is in it, so
// a wrong language does not transliterate the text.
inline std::vector<int> best_path(const float* logits, int V, int T, const std::vector<int>& scripts, int blank,
                                  int language_script = -1) {
    std::vector<int> path((size_t)T, blank);
    if (V <= 0 || T <= 0 || (int)scripts.size() < V || blank < 0 || blank >= V)
        return path;
    std::map<int, int> index; // script -> place in the sums
    std::vector<int> place((size_t)V, -1);
    for (int v = 0; v < V; v++)
        if (v != blank && scripts[v] >= 0)
            place[v] = index.emplace(scripts[v], (int)index.size()).first->second;
    const int n = (int)index.size();
    // of each frame and script: the best token and its probability
    std::vector<float> best((size_t)T * n), p_blank((size_t)T), sum((size_t)n);
    std::vector<int> token((size_t)T * n, blank);
    std::vector<double> total((size_t)n), sure((size_t)n);
    for (int t = 0; t < T; t++) {
        const float* row = logits + (size_t)t * V;
        float top = row[0];
        for (int v = 1; v < V; v++)
            top = row[v] > top ? row[v] : top;
        float *b = best.data() + (size_t)t * n, all = 0;
        sum.assign((size_t)n, 0.0f);
        for (int v = 0; v < V; v++) {
            if (row[v] < top - 20.0f)
                continue;
            const float p = std::exp(row[v] - top);
            all += p;
            if (v == blank)
                p_blank[t] = p;
            const int k = place[v];
            if (k < 0)
                continue;
            sum[k] += p;
            if (p > b[k]) {
                b[k] = p;
                token[(size_t)t * n + k] = v;
            }
        }
        p_blank[t] /= all;
        for (int k = 0; k < n; k++) {
            b[k] /= all;
            total[k] += sum[k] / all;
            sure[k] += b[k] > 0.5f ? b[k] : 0.0f;
        }
    }
    // The letters the model is sure of decide; without any, the probability of all
    int common = -1, latin = -1, chosen = -1, known = -1;
    double letters = 0;
    for (const auto& e : index)
        if (e.first != COMMON)
            letters += sure[e.second];
    const std::vector<double>& votes = letters > 0 ? sure : total;
    for (const auto& e : index) {
        if (e.first == COMMON)
            common = e.second;
        else if (chosen < 0 || votes[e.second] > votes[chosen])
            chosen = e.second;
        if (e.first == LATIN)
            latin = e.second;
        if (e.first == language_script)
            known = e.second;
    }
    if (known >= 0 && votes[known] >= 0.1 * letters)
        chosen = known;
    for (int t = 0; t < T; t++) {
        float p = 0;
        for (const int k : {chosen, latin == chosen ? -1 : latin, common}) {
            if (k < 0)
                continue;
            if (best[(size_t)t * n + k] > p) {
                p = best[(size_t)t * n + k];
                path[t] = token[(size_t)t * n + k];
            }
        }
        if (p_blank[t] >= 0.5f)
            path[t] = blank;
    }
    return path;
}

} // namespace core_ctc_script
