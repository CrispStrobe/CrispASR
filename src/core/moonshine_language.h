// core/moonshine_language.h — the language of a Moonshine model, from its name.
//
// The GGUF has no language field, and every Moonshine model speaks one language. The published names carry it:
// moonshine-tiny is English, moonshine-tiny-ja Japanese, moonshine-base-de-fidoriel German.
#pragma once

#include <cctype>
#include <string>

namespace core_moonshine {

// The code among the parts of a name that are separated by '-', '_' or '.', or null.
inline const char* language_part(const std::string& name) {
    std::string part;
    for (size_t i = 0; i <= name.size(); i++) {
        const char c = i < name.size() ? name[i] : '-';
        if (c != '-' && c != '_' && c != '.') {
            part += (char)std::tolower((unsigned char)c);
            continue;
        }
        for (const char* code : {"ar", "de", "es", "ja", "ko", "uk", "vi", "zh"})
            if (part == code)
                return code;
        part.clear();
    }
    return nullptr;
}

// Two-letter code, "en" if the name has none. The innermost file or folder called "moonshine" decides, so that
// moonshine-tiny-de/model.gguf is German and my-de-files/moonshine-tiny.gguf English; without one, the file name.
inline const char* language(const std::string& path) {
    const size_t file = path.find_last_of("/\\") + 1; // npos + 1 is 0
    for (size_t end = path.size();;) {
        const size_t begin = end ? path.find_last_of("/\\", end - 1) + 1 : 0;
        const std::string name = path.substr(begin, end - begin);
        std::string lower;
        for (const char c : name)
            lower += (char)std::tolower((unsigned char)c);
        const bool found = lower.find("moonshine") != std::string::npos;
        if (found || begin == 0) {
            const char* code = language_part(found ? name : path.substr(file));
            return code ? code : "en";
        }
        end = begin - 1;
    }
}

} // namespace core_moonshine
