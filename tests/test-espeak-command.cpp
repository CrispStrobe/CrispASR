// Where espeak-ng is installed only as a program, text and language of a TTS request go to it as arguments.
// Neither may run as a command. A script that prints its arguments takes the place of espeak-ng.
#include "phonemizer.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

int main() {
#ifndef _WIN32
    namespace fs = std::filesystem;
    char name[] = "/tmp/crispasr-espeak-XXXXXX";
    if (!mkdtemp(name))
        return 1;
    const fs::path dir = name;
    std::ofstream(dir / "espeak-ng") << "#!/bin/sh\nprintf '%s|%s' \"$4\" \"$6\"\n";
    fs::permissions(dir / "espeak-ng", fs::perms::owner_all);
    setenv("PATH", (dir.string() + ":" + std::getenv("PATH")).c_str(), 1);
    const std::string file = (dir / "ran").string();

    int failures = 0;
    const auto check = [&](const std::string& lang, const std::string& text) {
        std::string out;
        crispasr::phonemize_espeak_popen(lang, text, out);
        if (out != lang + "|" + text) {
            std::printf("[%s] [%s] arrived as [%s]\n", lang.c_str(), text.c_str(), out.c_str());
            failures++;
        }
    };
    check("de", "it's $(touch " + file + ") `touch " + file + "` $HOME");
    check("de", "' ; touch " + file + " #");
    check("de", "\\' \" & | < > \\");
    check("de", "-f file");
    check("de;touch " + file, "x");
    if (fs::exists(file)) {
        std::printf("a command ran\n");
        failures++;
    }
    fs::remove_all(dir);
    if (failures)
        return 1;
#endif
    if (crispasr::espeak_base_language("de-DE") != "de" || crispasr::espeak_base_language("fr") != "fr")
        return 1;
    std::printf("ok\n");
    return 0;
}
