// core/speecht5_text_follow.h — keeps SpeechT5's decoder from jumping ahead in the text.

#pragma once

#include <algorithm>
#include <vector>

// The decoder looks at one character of the text after the other. At times it looks ten or more characters
// ahead and the words between are not spoken ("late in the evening" -> "late evening"); the original does so
// too. Five heads follow the text exactly, {layer, head}. What they look at is the place in the text, and
// from the third layer on, characters more than four ahead of it score lower, by one for each character.
// A step is 32 ms, so four characters are never too few for speech. The limit is soft because a hard one
// got stuck in some sentences and repeated words.
namespace speecht5_text_follow {

constexpr int k_heads[5][2] = {{2, 0}, {2, 2}, {3, 0}, {3, 1}, {3, 5}};
constexpr int k_first_layer = 2;
constexpr int k_free_chars = 4;

// Only the published architecture has these heads.
inline bool supported(int layers, int heads) {
    return layers == 6 && heads == 12;
}

// Values to add to the scores of T characters.
inline std::vector<float> limit(int pos, int T) {
    std::vector<float> v(T, 0.0f);
    for (int j = std::max(0, pos + k_free_chars + 1); j < T; j++)
        v[j] = (float)(pos + k_free_chars - j);
    return v;
}

// The new place, from the sum of the five heads' weights. It never goes back.
inline int advance(int pos, const std::vector<float>& weights) {
    return std::max(pos, (int)(std::max_element(weights.begin(), weights.end()) - weights.begin()));
}

} // namespace speecht5_text_follow
