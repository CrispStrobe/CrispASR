// The language of a Moonshine model comes from its name (core/moonshine_language.h). A wrong answer refuses the
// language that the model speaks, or lets an English model answer a request for German.
#include <catch2/catch_test_macros.hpp>

#include "core/moonshine_language.h"

#include <string>

TEST_CASE("moonshine language from the model's name", "[unit][core][moonshine]") {
    const auto language = [](const char* path) { return std::string(core_moonshine::language(path)); };

    CHECK(language("moonshine-tiny-q8_0.gguf") == "en");
    CHECK(language("/models/moonshine-streaming-tiny.gguf") == "en");
    CHECK(language("/nonexistent.gguf") == "en");
    CHECK(language("") == "en");
    CHECK(language("/") == "en");

    for (const char* code : {"ar", "de", "es", "ja", "ko", "uk", "vi", "zh"}) {
        CHECK(language(("/m/moonshine-base-" + std::string(code) + "-q4_k.gguf").c_str()) == code);
        CHECK(language(("moonshine_tiny_" + std::string(code) + ".gguf").c_str()) == code);
    }
    CHECK(language("C:\\models\\Moonshine-Base-DE-fidoriel-q8_0.gguf") == "de");
    CHECK(language("moonshine-streaming-small-de-onnx/encoder_int8.onnx") == "de");
    CHECK(language("/hub/models--fidoriel--moonshine-tiny-de/snapshots/1/model.gguf") == "de");
    CHECK(language("/m/model-de.gguf") == "de");

    // Only whole parts count, and only in the name of the model
    CHECK(language("/my-demo/moonshine-tiny.gguf") == "en");
    CHECK(language("/my-de-files/moonshine-tiny.gguf") == "en");
    CHECK(language("/moonshine-de/moonshine-tiny.gguf") == "en");
    CHECK(language("/srv/data-archive/moonshine-base.gguf") == "en");
    CHECK(language("moonshine-tiny-decoder.gguf") == "en");
}
