// espeak_clauses.h - the punctuation that espeak-ng leaves out of its phonemes.
//
// espeak returns one clause at a time and moves the text pointer to the next one. It reads one character ahead, so
// for "Guten Morgen, ich" the first clause ends after "i". Voices that were trained with punctuation (Piper: the
// clause's mark follows its phonemes) pause and raise the voice by it. espeak_TextToPhonemesWithTerminator() would
// tell the mark, but only espeak-ng 1.52 and newer have it.
#pragma once

#include <cstring>
#include <string>
#include <vector>

namespace core_espeak {

// The character that ends before `end`; its first byte is returned.
inline const char* previous_char(const char* begin, const char* end) {
    const char* p = end;
    while (p > begin) {
        --p;
        if (((unsigned char)*p & 0xC0) != 0x80)
            break;
    }
    return p;
}

// The mark for one character, 0 for none. A dash separates like a semicolon, as in espeak.
inline char mark_of(const std::string& c) {
    if (c.size() == 1 && std::strchr(".,;:!?", c[0]))
        return c[0];
    static const struct {
        const char* text;
        char mark;
    } others[] = {{"–", ';'},  {"—", ';'},  {"。", '.'}, {"，", ','}, {"、", ','}, {"！", '!'}, {"？", '?'},
                  {"；", ';'}, {"：", ':'}, {"،", ','},  {"؟", '?'},  {"؛", ';'},  {"।", '.'}};
    for (const auto& o : others)
        if (c == o.text)
            return o.mark;
    return 0;
}

inline bool space_or_quote(const std::string& c) {
    static const char* const skipped[] = {" ", "\t", "\n", "\r", "\"", "'", "(", ")", "[", "]",      "«",
                                          "»", "“",  "”",  "„",  "‘",  "’", "‚", "‹", "›", "\u00a0", "\u202f"};
    for (const char* s : skipped)
        if (c == s)
            return true;
    return false;
}

// The mark that ended the clause which espeak read from [begin, end), 0 for none. `last`: nothing follows.
inline char clause_mark(const char* begin, const char* end, bool last) {
    bool ahead = !last; // one character of the next clause can be part of the range
    while (end > begin) {
        const char* p = previous_char(begin, end);
        const std::string c(p, end);
        if (const char mark = mark_of(c)) {
            const char* const q = previous_char(begin, p);
            if (q == p || !mark_of(std::string(q, p)))
                return mark;
            end = p; // of "?!" the first counts
            continue;
        }
        if (!space_or_quote(c)) {
            if (!ahead)
                return 0;
            ahead = false;
        }
        end = p;
    }
    return 0;
}

// The marks in a text that end a clause, in order: those before a space or the end.
inline std::vector<char> clause_marks(const std::string& text) {
    std::vector<char> marks;
    const char* const end = text.data() + text.size();
    char pending = 0;
    for (const char* p = text.data(); p < end;) {
        const char* q = p + 1;
        while (q < end && ((unsigned char)*q & 0xC0) == 0x80)
            ++q;
        const std::string c(p, q);
        const char mark = mark_of(c);
        if (mark) {
            if (!pending)
                pending = mark; // "?!" is one, "?"
        } else if (space_or_quote(c)) {
            if (pending && std::strchr(" \t\r\n", c[0])) {
                marks.push_back(pending);
                pending = 0;
            }
        } else
            pending = 0;
        p = q;
    }
    if (pending)
        marks.push_back(pending);
    return marks;
}

// Adds a clause: "ɡˈuːtən mˈɔɾɡən" and ',' and the next one become "ɡˈuːtən mˈɔɾɡən, ɪç kˈɔmə".
inline void add_clause(std::string& out, const std::string& phonemes, char mark) {
    size_t from = 0;
    while (from < phonemes.size() && phonemes[from] == ' ')
        ++from;
    if (from == phonemes.size())
        return;
    if (!out.empty())
        out += ' ';
    out.append(phonemes, from, std::string::npos);
    while (out.back() == ' ')
        out.pop_back();
    if (mark)
        out += mark;
}

} // namespace core_espeak
