#include "nemotron_fa_unicode.h"

#include <unicode/uchar.h>
#include <unicode/unorm2.h>
#include <unicode/ustring.h>
#include <unicode/utf16.h>

#include <limits>
#include <vector>

namespace nemotron_fa {
namespace {

// Python str.isspace additionally includes the four information separators.
bool whitespace(UChar32 cp) {
    return u_isUWhiteSpace(cp) || (cp >= 0x1c && cp <= 0x1f);
}

bool content(UChar32 cp) {
    switch (u_charType(cp)) {
    case U_UPPERCASE_LETTER:
    case U_LOWERCASE_LETTER:
    case U_TITLECASE_LETTER:
    case U_MODIFIER_LETTER:
    case U_OTHER_LETTER:
    case U_NON_SPACING_MARK:
    case U_ENCLOSING_MARK:
    case U_COMBINING_SPACING_MARK:
    case U_DECIMAL_DIGIT_NUMBER:
    case U_LETTER_NUMBER:
    case U_OTHER_NUMBER:
        return true;
    default:
        return cp == '\'' || cp == '-' || cp == ' ';
    }
}

bool trim_character(char c) {
    return c == '\'' || c == '-' || c == ' ';
}

void append_utf8(std::string& dst, UChar32 cp) {
    // All values originate in strict UTF-16 conversion/normalization.
    if (cp <= 0x7f) {
        dst.push_back(char(cp));
    } else if (cp <= 0x7ff) {
        dst.push_back(char(0xc0 | (cp >> 6)));
        dst.push_back(char(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        dst.push_back(char(0xe0 | (cp >> 12)));
        dst.push_back(char(0x80 | ((cp >> 6) & 0x3f)));
        dst.push_back(char(0x80 | (cp & 0x3f)));
    } else {
        dst.push_back(char(0xf0 | (cp >> 18)));
        dst.push_back(char(0x80 | ((cp >> 12) & 0x3f)));
        dst.push_back(char(0x80 | ((cp >> 6) & 0x3f)));
        dst.push_back(char(0x80 | (cp & 0x3f)));
    }
}

} // namespace

std::string tokenizer_unicode_version() {
    UVersionInfo version;
    u_getUnicodeVersion(version);
    char text[U_MAX_VERSION_STRING_LENGTH];
    u_versionToString(version, text);
    return text;
}

bool clean_unit_unicode(const std::string& original, std::string& cleaned, std::string& error) {
    cleaned.clear();
    error.clear();
    if (original.empty() || original.size() > 1024 * 1024) {
        error = "empty or oversized explicit transcript unit";
        return false;
    }
    UErrorCode status = U_ZERO_ERROR;
    int32_t count = 0;
    u_strFromUTF8(nullptr, 0, &count, original.data(), int32_t(original.size()), &status);
    if (status != U_BUFFER_OVERFLOW_ERROR || count <= 0 || count == std::numeric_limits<int32_t>::max()) {
        error = "invalid UTF-8 transcript unit";
        return false;
    }
    status = U_ZERO_ERROR;
    std::vector<UChar> utf16(size_t(count) + 1);
    u_strFromUTF8(utf16.data(), int32_t(utf16.size()), &count, original.data(), int32_t(original.size()), &status);
    if (U_FAILURE(status)) {
        error = "invalid UTF-8 transcript unit";
        return false;
    }
    for (int32_t i = 0; i < count;) {
        UChar32 cp;
        U16_NEXT(utf16.data(), i, count, cp);
        if (whitespace(cp)) {
            error = "expected an explicit unit without whitespace";
            return false;
        }
    }

    status = U_ZERO_ERROR;
    const auto* normalizer = unorm2_getNFKCInstance(&status);
    if (U_FAILURE(status)) {
        error = "cannot initialize NFKC";
        return false;
    }
    int32_t normalized_count = unorm2_normalize(normalizer, utf16.data(), count, nullptr, 0, &status);
    if (status != U_BUFFER_OVERFLOW_ERROR || normalized_count <= 0 ||
        normalized_count == std::numeric_limits<int32_t>::max()) {
        error = "cannot normalize transcript unit";
        return false;
    }
    status = U_ZERO_ERROR;
    std::vector<UChar> normalized(size_t(normalized_count) + 1);
    normalized_count =
        unorm2_normalize(normalizer, utf16.data(), count, normalized.data(), int32_t(normalized.size()), &status);
    if (U_FAILURE(status)) {
        error = "cannot normalize transcript unit";
        return false;
    }

    // Upstream strips Unicode whitespace before category filtering and trims
    // ASCII apostrophe, hyphen and space afterwards. The two boundary passes
    // are equivalent here because other whitespace is removed by filtering.
    std::string filtered;
    for (int32_t i = 0; i < normalized_count;) {
        UChar32 cp;
        U16_NEXT(normalized.data(), i, normalized_count, cp);
        if (cp == 0x2018 || cp == 0x2019)
            cp = '\'';
        if (content(cp))
            append_utf8(filtered, cp);
    }
    size_t begin = 0, end = filtered.size();
    while (begin < end && trim_character(filtered[begin]))
        ++begin;
    while (end > begin && trim_character(filtered[end - 1]))
        --end;
    if (begin == end || filtered.find(' ', begin) < end) {
        error = "expected nonempty cleaned single units";
        return false;
    }
    cleaned.assign(filtered, begin, end - begin);
    return true;
}

} // namespace nemotron_fa
