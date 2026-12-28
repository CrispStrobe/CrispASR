// tada_word_length.h — recognizes a word that TADA gave no time.

#pragma once

#include <string>

// TADA draws the length of every token from noise. Now and then a long word gets a single frame of
// 20 ms and is not heard, most often the last one of a sentence. In 32 takes the words of four or
// more letters had 3 frames or more, except in the four takes with a missing word, where it was 1.
// `token` is the vocabulary entry; characters outside ASCII are not counted, so other scripts are
// left alone.
inline bool tada_word_collapsed(const std::string& token, int frames) {
    int letters = 0;
    for (const unsigned char ch : token)
        letters += (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
    return letters >= 4 && frames <= 1;
}
