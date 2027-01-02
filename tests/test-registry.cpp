// test-registry.cpp — unit tests for crispasr_model_registry.
//
// Verifies registry lookup, backend listing, and filename-based reverse
// lookup. No network, no models — pure in-memory registry queries.

#include <catch2/catch_test_macros.hpp>

#include "crispasr_model_registry.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

TEST_CASE("registry: lookup known backend returns valid entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup("whisper", e);
    REQUIRE(found);
    REQUIRE(std::string(e.filename).find("ggml") != std::string::npos);
    REQUIRE(std::string(e.url).find("huggingface") != std::string::npos);
}

TEST_CASE("registry: lookup unknown backend returns false", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup("nonexistent-backend-xyz", e);
    REQUIRE_FALSE(found);
}

TEST_CASE("registry: TinyASR resolves fixed provider bundles", "[unit][registry][tinyasr]") {
    CrispasrRegistryEntry en, ko, alias;
    REQUIRE(crispasr_registry_lookup("tinyasr", en));
    REQUIRE(crispasr_registry_lookup("tinyasr-en-ru-uk", alias));
    REQUIRE(crispasr_registry_lookup("tinyasr-ko", ko));
    REQUIRE(en.filename == "tinyasr-en-ru-uk-provider.gguf");
    REQUIRE(alias.url == en.url);
    REQUIRE(en.url == "https://huggingface.co/cstr/TinyASR-GGUF/resolve/"
                      "65b690cb2ff16d1091c9e36e402404828c23421c/tinyasr-en-ru-uk-provider.gguf");
    REQUIRE(ko.filename == "tinyasr-ko-provider.gguf");
    REQUIRE(ko.url != en.url);
    REQUIRE(en.license == "Apache-2.0");
    REQUIRE(en.companion_filename.empty());
    REQUIRE(ko.companion_filename.empty());
    REQUIRE_FALSE(crispasr_registry_lookup("tinyasr", alias, "q8_0"));
    REQUIRE_FALSE(crispasr_registry_lookup("tinyasr-ko", alias, "q4_k"));
}

TEST_CASE("registry: Cohere Transcribe 2 model families select only published profiles", "[unit][registry]") {
    CrispasrRegistryEntry old, full, nano, entry;
    REQUIRE(crispasr_registry_lookup("cohere", old));
    REQUIRE(crispasr_registry_lookup("cohere_v2", full));
    REQUIRE(crispasr_registry_lookup("cohere-transcribe-2.0-nano", nano));
    REQUIRE(old.filename == "cohere-transcribe-q4_k.gguf");
    REQUIRE(full.filename == "cohere-transcribe-2-q8_0.gguf");
    REQUIRE(nano.filename == "cohere-transcribe-2-nano-q8_0.gguf");
    REQUIRE(full.license == "Apache-2.0");
    REQUIRE(nano.license == "Apache-2.0");
    for (const char* quant : {"q4_k", "q5_0", "q5_k", "q6_k", "q8_0", "f16"}) {
        REQUIRE(crispasr_registry_lookup("cohere-transcribe-2", entry, quant));
        REQUIRE(entry.filename == std::string("cohere-transcribe-2-") + quant + ".gguf");
        REQUIRE(entry.url.find("/22225efed010d41d55c7b6e188111088fab07be4/") != std::string::npos);
        REQUIRE(crispasr_registry_lookup("cohere-transcribe-2-nano", entry, quant));
        REQUIRE(entry.filename == std::string("cohere-transcribe-2-nano-") + quant + ".gguf");
        REQUIRE(entry.url.find("/e6ea048e799a67d0d41085ccb48d72f34a6aaecb/") != std::string::npos);
    }
    REQUIRE_FALSE(crispasr_registry_lookup("cohere_v2", entry, "q4_k_m"));
    REQUIRE_FALSE(crispasr_registry_lookup("cohere-v2-nano", entry, "q8_0-dec-q4_k"));
    REQUIRE(crispasr_registry_lookup_by_filename("cohere-transcribe-2-q4_k-down-q5_k.gguf", entry));
    REQUIRE_FALSE(crispasr_registry_lookup_by_filename("cohere-transcribe-2-q4_k-down-q5_k.gguf", entry, "q8_0"));
    REQUIRE(crispasr_registry_blocks_default_fallback("cohere-transcribe-2-nano-q4_k_m.gguf"));
}

TEST_CASE("registry: Zonos3 aliases retain the qualified backbone and adjacent decoder", "[unit][registry]") {
    for (const char* key : {"zonos3", "zonos3-mini", "zonos3_mini"}) {
        CrispasrRegistryBundle bundle;
        REQUIRE(crispasr_registry_default_bundle(key, bundle));
        REQUIRE(bundle.backend == "zonos3");
        REQUIRE(bundle.license == "Apache-2.0");
        REQUIRE(bundle.artifacts.size() == 2);
        REQUIRE(bundle.artifacts[0].filename == "zonos3-mini-backbone-ptq.gguf");
        REQUIRE(bundle.artifacts[0].url == "https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/"
                                           "2921b8821772b0bd10a04456863d21abf9d2f283/gguf/backbone-ptq.gguf");
        REQUIRE(bundle.artifacts[1].filename == "zac-keep2.gguf");
        REQUIRE(bundle.artifacts[1].url == "https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/"
                                           "2921b8821772b0bd10a04456863d21abf9d2f283/gguf/zac-keep2.gguf");
        CrispasrRegistryEntry entry;
        REQUIRE_FALSE(crispasr_registry_lookup(key, entry, "q8_0"));
    }
}

TEST_CASE("registry: CSM runtime aliases select the existing canonical model", "[unit][registry]") {
    CrispasrRegistryEntry canonical, entry;
    REQUIRE(crispasr_registry_lookup("csm", canonical));
    for (const char* key : {"csm-tts", "csm_tts", "sesame", "sesame-csm"}) {
        REQUIRE(crispasr_registry_lookup(key, entry));
        REQUIRE(entry.backend == "csm");
        REQUIRE(entry.filename == canonical.filename);
        REQUIRE(entry.url == canonical.url);
    }
}

TEST_CASE("registry: Qwen3 Ultra aligner resolves the pinned F16 and keeps the aligner filename", "[unit][registry]") {
    CrispasrRegistryEntry entry;
    REQUIRE(crispasr_registry_lookup("qwen3-forced-aligner-ultra", entry));
    REQUIRE(entry.filename == "qwen3-forced-aligner-ultra-f16.gguf");
    REQUIRE(entry.url == "https://huggingface.co/cstr/qwen3-forced-aligner-ultra-GGUF/resolve/"
                         "992f8360e1e99cc5dae6bb162c530cd927e14a30/qwen3-forced-aligner-ultra-f16.gguf");
    // The aligner dispatch keys on "forced-aligner" in the filename.
    REQUIRE(entry.filename.find("forced-aligner") != std::string::npos);
}

TEST_CASE("registry: Nemotron defaults only to the pinned qualified F16", "[unit][registry][nemotron]") {
    CrispasrRegistryEntry entry;
    REQUIRE(crispasr_registry_lookup("nemotron", entry));
    REQUIRE(entry.filename == "nemotron-3.5-asr-streaming-0.6b-f16.gguf");
    REQUIRE(entry.url == "https://huggingface.co/cstr/nemotron-3.5-asr-streaming-GGUF/resolve/"
                         "bbd95a9ca5fa0dfca3312a122dfc45a2b578b9c2/nemotron-3.5-asr-streaming-0.6b-f16.gguf");
    REQUIRE(entry.approx_size == "~1.3 GB");
    REQUIRE(entry.license == "OpenMDW-1.1");
    REQUIRE(crispasr_registry_lookup("nemotron", entry, "f16"));
    REQUIRE(entry.filename == "nemotron-3.5-asr-streaming-0.6b-f16.gguf");
    for (const char* quant : {"q4_k", "q8_0", "q6_k", "bf16", "f32"}) {
        REQUIRE_FALSE(crispasr_registry_lookup("nemotron", entry, quant));
        REQUIRE_FALSE(crispasr_registry_lookup_by_filename("nemotron-3.5-asr-streaming-0.6b-f16.gguf", entry, quant));
        REQUIRE_FALSE(crispasr_registry_lookup_by_filename(
            std::string("nemotron-3.5-asr-streaming-0.6b-") + quant + ".gguf", entry));
    }
}

TEST_CASE("registry: Nemotron default retains full OpenMDW terms and origin", "[unit][registry][nemotron]") {
    CrispasrRegistryBundle bundle;
    REQUIRE(crispasr_registry_default_bundle("nemotron", bundle));
    REQUIRE(bundle.license == "OpenMDW-1.1");
    REQUIRE_FALSE(bundle.requires_license_acceptance);
    REQUIRE(bundle.artifacts.size() == 3);
    REQUIRE(bundle.artifacts[0].filename == "nemotron-3.5-asr-streaming-0.6b-f16.gguf");
    REQUIRE(bundle.artifacts[0].kind == CrispasrRegistryArtifactKind::Primary);
    const char* names[] = {"LICENSE-OpenMDW-1.1.txt", "NOTICE.txt"};
    for (size_t i = 1; i < bundle.artifacts.size(); ++i) {
        REQUIRE(bundle.artifacts[i].kind == CrispasrRegistryArtifactKind::Extra);
        REQUIRE(bundle.artifacts[i].filename == std::string("nemotron-3.5-asr-streaming-0.6b/") + names[i - 1]);
        REQUIRE(bundle.artifacts[i].url ==
                std::string("https://raw.githubusercontent.com/CrispStrobe/CrispASR/"
                            "102cd6bfc233c3d5d211966718d3de0e4401f836/docs/nemotron-model-notices/") +
                    names[i - 1]);
    }
}

TEST_CASE("resolver: Nemotron Q4 cache and filenames cannot substitute for the F16 default",
          "[unit][registry][nemotron]") {
    const std::filesystem::path cache = "test-registry-nemotron-cache";
    const std::string prefix = "nemotron-3.5-asr-streaming-0.6b-";
    const std::string f16 = prefix + "f16.gguf", q4 = prefix + "q4_k.gguf";
    std::filesystem::create_directories(cache);
    {
        std::ofstream fixture(cache / q4, std::ios::binary);
        fixture << "existing explicitly selected diagnostic model fixture";
    }
    CrispasrRegistryEntry entry;
    REQUIRE(crispasr_registry_lookup("nemotron", entry));
    REQUIRE(entry.filename == f16);
    CHECK_FALSE(crispasr_find_cached_model(entry, cache.string()));
    CHECK(crispasr_resolve_model(q4, "nemotron", true, cache.string(), false) == (cache / q4).string());
    std::filesystem::remove(cache / q4);
    {
        std::ofstream fixture(cache / f16, std::ios::binary);
        fixture << "qualified default identity fixture";
    }
    REQUIRE(crispasr_find_cached_model(entry, cache.string()));
    CHECK(entry.filename == f16);
    for (const char* quant : {"q4_k", "q8_0", "q6_k"}) {
        const std::string requested = prefix + quant + ".gguf";
        CHECK(crispasr_resolve_model(requested, "nemotron", true, cache.string(), false) == requested);
        CHECK_FALSE(crispasr_find_cached_model(entry, cache.string(), quant));
    }
    CHECK(crispasr_resolve_model(f16, "nemotron", true, cache.string(), false) == (cache / f16).string());
    std::filesystem::remove_all(cache);
}

TEST_CASE("registry: Phonon-2 selects Q8 and resolves alternate GGUF quants", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("phonon2", e));
    REQUIRE(e.filename == "phonon2-q8_0.gguf");
    REQUIRE(e.approx_size == "~674 MB");
    REQUIRE(e.license.find("CC-BY-4.0") != std::string::npos);
    REQUIRE(crispasr_registry_lookup("phonon2", e, "f16"));
    REQUIRE(e.filename == "phonon2-f16.gguf");
    REQUIRE(e.url.find("phonon2-f16.gguf") != std::string::npos);
    REQUIRE(e.approx_size.empty());
    REQUIRE(crispasr_registry_lookup("phonon2", e, "q4_k"));
    REQUIRE(e.backend == "phonon2");
    REQUIRE(e.filename == "phonon2-q4_k.gguf");
    REQUIRE(crispasr_registry_lookup_by_filename("phonon2-q8_0.gguf", e));
    REQUIRE(e.backend == "phonon2");
}

TEST_CASE("registry: voice-isolator offline and realtime resolve their own files", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("voice-isolator", e));
    REQUIRE(e.filename == "voice-isolator-q8_0.gguf");
    REQUIRE(e.license == "Apache-2.0");
    REQUIRE(crispasr_registry_lookup("voice-isolator", e, "f16"));
    REQUIRE(e.filename == "voice-isolator-f16.gguf");
    REQUIRE(crispasr_registry_lookup("voice-isolator", e, "q4_k"));
    REQUIRE(e.filename == "voice-isolator-q4_k.gguf");
    REQUIRE(crispasr_registry_lookup("voice-isolator-realtime", e));
    REQUIRE(e.filename == "voice-isolator-realtime-q8_0.gguf");
    REQUIRE_FALSE(crispasr_registry_lookup("voice-isolator-realtime", e, "q4_k"));
    REQUIRE(crispasr_registry_lookup_by_filename("voice-isolator-realtime-f16.gguf", e));
    REQUIRE(e.backend == "voice-isolator-realtime");
}

TEST_CASE("registry: mini-bs-roformer defaults to Q8_0 and resolves qualified quants", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("mini-bs-roformer", e));
    REQUIRE(e.filename == "mini-bs-roformer-q8_0.gguf");
    REQUIRE(e.approx_size == "~50 MB");
    REQUIRE(e.license == "MIT");
    REQUIRE(crispasr_registry_lookup("mini-bs-roformer", e, "q4_k"));
    REQUIRE(e.filename == "mini-bs-roformer-q4_k.gguf");
    REQUIRE(e.approx_size == "~37 MB");
    REQUIRE(crispasr_registry_lookup("mini-bs-roformer", e, "f16"));
    REQUIRE(e.filename == "mini-bs-roformer-f16.gguf");
    REQUIRE(e.approx_size == "~88 MB");
    REQUIRE_FALSE(crispasr_registry_lookup("mini-bs-roformer", e, "q5_0"));
    REQUIRE(crispasr_registry_lookup_by_filename("mini-bs-roformer-q8_0.gguf", e));
    REQUIRE(e.backend == "mini-bs-roformer");
    REQUIRE(crispasr_registry_lookup_by_filename("mini-bs-roformer-q4_k.gguf", e));
    REQUIRE(e.backend == "mini-bs-roformer");
    REQUIRE(crispasr_registry_lookup_by_filename("mini-bs-roformer-f16.gguf", e));
    REQUIRE(e.backend == "mini-bs-roformer");
}

TEST_CASE("registry: lfm3-audio defaults to Q4_K and resolves Q8_0/F16", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("lfm3-audio", e));
    REQUIRE(e.filename == "lfm3-audio-2b-q4_k.gguf");
    REQUIRE(e.url.find("cstr/lfm3-audio-2b-GGUF") != std::string::npos);
    REQUIRE(e.license.rfind("lfm1.0", 0) == 0);
    REQUIRE(crispasr_registry_lookup("lfm3-audio", e, "q8_0"));
    REQUIRE(e.filename == "lfm3-audio-2b-q8_0.gguf");
    REQUIRE(crispasr_registry_lookup("lfm3-audio", e, "f16"));
    REQUIRE(e.filename == "lfm3-audio-2b-f16.gguf");
    REQUIRE_FALSE(crispasr_registry_lookup("lfm3-audio", e, "q5_0"));
    REQUIRE(crispasr_registry_lookup_by_filename("lfm3-audio-2b-q8_0.gguf", e));
    REQUIRE(e.backend == "lfm3-audio");
}

TEST_CASE("registry: lfm3-audio rows carry the F16 LiquidCodec companion for speech output", "[unit][registry]") {
    // #743 TTS: the runtime loads lfm3-liquid-codec-f16.gguf from next to the model, so -m auto must
    // fetch it with every lfm3-audio / lfm3-omni file, from that model's own GGUF repo, and
    // --model-quant must not rename it (the codec is published at F16 only).
    const std::string codec = "lfm3-liquid-codec-f16.gguf";
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("lfm3-audio", e));
    REQUIRE(e.companion_filename == codec);
    REQUIRE(e.companion_url == "https://huggingface.co/cstr/lfm3-audio-2b-GGUF/resolve/main/" + codec);
    REQUIRE(e.companion_approx_size == "~150 MB");
    for (const char* q : {"q4_k", "q8_0", "f16"}) {
        REQUIRE(crispasr_registry_lookup("lfm3-audio", e, q));
        REQUIRE(e.companion_filename == codec);
        REQUIRE(e.companion_url == "https://huggingface.co/cstr/lfm3-audio-2b-GGUF/resolve/main/" + codec);
    }
    for (const char* q : {"q8_0", "f16"}) {
        const std::string name = std::string("lfm3-omni-2b-") + q + ".gguf";
        REQUIRE(crispasr_registry_lookup_by_filename(name, e));
        REQUIRE(e.companion_filename == codec);
        REQUIRE(e.companion_url == "https://huggingface.co/cstr/lfm3-omni-2b-GGUF/resolve/main/" + codec);
        REQUIRE(crispasr_registry_lookup_by_filename(name, e, "f16"));
        REQUIRE(e.companion_filename == codec);
    }
    // the companion itself resolves by name, and only by its one published name
    REQUIRE(crispasr_registry_lookup_by_filename(codec, e));
    REQUIRE(e.backend == "lfm3-audio");
    REQUIRE(e.url.find("/" + codec) != std::string::npos);
    REQUIRE_FALSE(crispasr_registry_lookup_by_filename("lfm3-liquid-codec-q8_0.gguf", e, "q8_0"));
    // a quant-suffixed companion that is NOT pinned still follows --model-quant
    REQUIRE(crispasr_registry_lookup("chatterbox", e, "q4_k"));
    REQUIRE(e.companion_filename == "chatterbox-v3-s3gen-q4_k.gguf");
    // the default bundle lists the codec as the companion artifact
    CrispasrRegistryBundle b;
    REQUIRE(crispasr_registry_default_bundle("lfm3-audio", b));
    REQUIRE(b.artifacts.size() >= 2);
    REQUIRE(b.artifacts[1].filename == codec);
}

TEST_CASE("registry: lfm3-omni files resolve by name on the lfm3-audio backend", "[unit][registry]") {
    CrispasrRegistryEntry e;
    // -m auto stays LFM3-Audio; the Omni rows come after it.
    REQUIRE(crispasr_registry_lookup("lfm3-audio", e));
    REQUIRE(e.filename == "lfm3-audio-2b-q4_k.gguf");
    for (const char* q : {"q8_0", "f16"}) {
        const std::string name = std::string("lfm3-omni-2b-") + q + ".gguf";
        REQUIRE(crispasr_registry_lookup_by_filename(name, e));
        REQUIRE(e.backend == "lfm3-audio");
        REQUIRE(e.filename == name);
        REQUIRE(e.url == "https://huggingface.co/cstr/lfm3-omni-2b-GGUF/resolve/main/" + name);
        REQUIRE(e.license.rfind("lfm1.0", 0) == 0);
        REQUIRE(e.license.find("LiquidAI/LFM3-Omni-2B") != std::string::npos);
        REQUIRE_FALSE(e.approx_size.empty());
    }
    // --model-quant on an Omni file stays on the Omni repo; Q4_K is withheld for Omni
    REQUIRE(crispasr_registry_lookup_by_filename("lfm3-omni-2b-q8_0.gguf", e, "f16"));
    REQUIRE(e.filename == "lfm3-omni-2b-f16.gguf");
    REQUIRE(e.url.find("cstr/lfm3-omni-2b-GGUF") != std::string::npos);
    REQUIRE_FALSE(crispasr_registry_lookup_by_filename("lfm3-omni-2b-q8_0.gguf", e, "q4_k"));
    REQUIRE_FALSE(crispasr_registry_lookup_by_filename("lfm3-omni-2b-q4_k.gguf", e));
}

TEST_CASE("registry: default bundle reports the exact canonical artifacts", "[unit][registry]") {
    CrispasrRegistryBundle bundle;
    REQUIRE(crispasr_registry_default_bundle("omnivoice", bundle));
    REQUIRE(bundle.backend == "omnivoice");
    REQUIRE(bundle.requires_license_acceptance);
    REQUIRE(bundle.license.find("omnivoice-terms") == 0);
    REQUIRE(bundle.artifacts.size() == 2);
    REQUIRE(bundle.artifacts[0].kind == CrispasrRegistryArtifactKind::Primary);
    REQUIRE(bundle.artifacts[0].filename == "omnivoice-f16.gguf");
    REQUIRE(bundle.artifacts[1].kind == CrispasrRegistryArtifactKind::Companion);
    REQUIRE(bundle.artifacts[1].filename == "omnivoice-tokenizer-f16.gguf");
}

TEST_CASE("registry: default bundle resolves aliases and includes extras", "[unit][registry]") {
    CrispasrRegistryBundle bundle;
    REQUIRE(crispasr_registry_default_bundle("cosyvoice3", bundle));
    REQUIRE(bundle.backend == "cosyvoice3-tts");
    REQUIRE(bundle.artifacts.size() == 6);
    REQUIRE(bundle.artifacts[0].kind == CrispasrRegistryArtifactKind::Primary);
    REQUIRE(bundle.artifacts[1].kind == CrispasrRegistryArtifactKind::Companion);
    for (size_t i = 2; i < bundle.artifacts.size(); ++i) {
        REQUIRE(bundle.artifacts[i].kind == CrispasrRegistryArtifactKind::Extra);
        REQUIRE(bundle.artifacts[i].approx_size.empty());
    }
}

TEST_CASE("registry: default bundle preserves license metadata", "[unit][registry]") {
    CrispasrRegistryBundle bundle;
    REQUIRE(crispasr_registry_default_bundle("voxtral-tts", bundle));
    REQUIRE_FALSE(bundle.license.empty());
    REQUIRE(bundle.requires_license_acceptance);
}

TEST_CASE("registry: non-permissive supported weights carry policy metadata", "[unit][registry][license]") {
    struct Expected {
        const char* backend;
        const char* needle;
        bool requires_acceptance;
    } cases[] = {
        {"parakeet", "CC-BY-4.0", false},
        {"canary", "CC-BY-4.0", false},
        {"fastconformer-ctc", "CC-BY-4.0", false},
        {"fastpitch", "CC-BY-4.0", false},
        {"outetts", "CC-BY-NC-SA-4.0", true},
        {"wespeaker", "CC-BY-4.0", false},
        {"lid-fasttext176", "CC-BY-NC-4.0", true},
        {"lfm2-audio", "lfm1.0", true},
        {"lfm3-audio", "lfm1.0", true},
        {"funasr", "funasr-v1.1", true},
        {"sensevoice", "funasr-v1.1", true},
        {"gemma4-e2b", "gemma-terms", true},
        {"pocket-tts", "pocket-tts-terms", true},
        {"tada", "llama3.2", true},
        {"orpheus", "llama3.2", true},
        {"omnivoice", "omnivoice-terms", true},
        {"supertonic", "OpenRAIL-M", true},
        {"oruk-fourier-2b", "CC-BY-NC-4.0", true},
        {"mtsidon", "CC-BY-NC-4.0", true},
    };
    for (const auto& c : cases) {
        CrispasrRegistryEntry e;
        REQUIRE(crispasr_registry_lookup(c.backend, e));
        REQUIRE(std::string(e.license).find(c.needle) != std::string::npos);
        REQUIRE(crispasr_license_requires_acceptance(e.license) == c.requires_acceptance);
    }
}

TEST_CASE("registry: NC acceptance does not accept a custom bundle license", "[unit][registry][license]") {
    REQUIRE(crispasr_license_requires_acceptance("CC-BY-NC-4.0"));
    REQUIRE(crispasr_license_accepted("CC-BY-NC-4.0", "cc-by-nc-4.0"));
    REQUIRE_FALSE(crispasr_license_accepted("omnivoice-terms", "cc-by-nc-4.0"));
    REQUIRE_FALSE(crispasr_license_accepted("OpenRAIL-M", "cc-by-nc-4.0"));
    REQUIRE(crispasr_license_requires_acceptance("CreativeML-OpenRAIL-M"));
    REQUIRE(crispasr_license_accepted("OpenRAIL-M", "openrail-m"));
    REQUIRE_FALSE(crispasr_license_requires_acceptance("CC-BY-4.0"));
    REQUIRE_FALSE(crispasr_license_requires_acceptance("MIT"));
}

TEST_CASE("registry: NVIDIA and OmniVoice acceptance affirm distinct full terms", "[unit][registry][license]") {
    REQUIRE(crispasr_license_requires_acceptance("NVIDIA-Open-Model-License"));
    REQUIRE(crispasr_license_accepted("NVIDIA-Open-Model-License", "nvidia-open-model-license"));
    REQUIRE_FALSE(crispasr_license_accepted("NVIDIA-Open-Model-License", "cc-by-nc-4.0"));
    REQUIRE_FALSE(crispasr_license_accepted("NVIDIA-Open-Model-License", "apache-2.0"));
    REQUIRE(crispasr_license_requires_acceptance("omnivoice-terms"));
    REQUIRE(crispasr_license_accepted("omnivoice-terms", "omnivoice-terms"));
    REQUIRE_FALSE(crispasr_license_accepted("omnivoice-terms", "nvidia-open-model-license"));
    REQUIRE_FALSE(crispasr_license_accepted("NVIDIA-Open-Model-License", "omnivoice-terms"));
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("omnivoice", e));
    REQUIRE(e.license.find("100,000") != std::string::npos);
    REQUIRE(e.license.find("materials/outputs") != std::string::npos);
}

TEST_CASE("registry: PLaMo 3 Translate is gated under its own licence tag", "[unit][registry][license]") {
    // #745. Commercial use needs registration with PFN, so -m auto must not
    // download it silently, and accepting it must not accept other terms.
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("plamo-3-translate", e));
    REQUIRE(e.filename == "plamo-3-translate-0.8b-Q4_K_M.gguf");
    REQUIRE(e.url.find("huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF/") != std::string::npos);
    REQUIRE(e.license.rfind("plamo-community-license", 0) == 0);
    REQUIRE(e.license.find("plamo-community-license-en") != std::string::npos);
    REQUIRE(e.license.find("Built with PLaMo") != std::string::npos);
    REQUIRE(crispasr_license_tag(e.license) == "plamo-community-license");
    REQUIRE(crispasr_license_requires_acceptance(e.license));
    REQUIRE(crispasr_license_accepted(e.license, "plamo-community-license"));
    REQUIRE_FALSE(crispasr_license_accepted(e.license, "other"));
    REQUIRE_FALSE(crispasr_license_accepted("other — BreezeBlue", "plamo-community-license"));
}

TEST_CASE("registry: the Breeze TTS 2 non-commercial gate actually blocks", "[unit][registry][license]") {
    // #412. The weights are non-commercial and this is the only thing standing
    // between `-m auto` and downloading them without acceptance, so it gets its
    // own test rather than a row in the table above.
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("bt2-tts", e));

    // The prose a user is shown must actually say what the restriction is.
    REQUIRE(std::string(e.license).find("NON-COMMERCIAL") != std::string::npos);
    REQUIRE(std::string(e.license).find("BreezeBlue") != std::string::npos);

    // The gate fires.
    REQUIRE(crispasr_license_requires_acceptance(e.license));

    // ...and the bundle -m auto consults agrees. A gate that is true in one
    // accessor and false in the one the download path reads is not a gate.
    CrispasrRegistryBundle bundle;
    REQUIRE(crispasr_registry_default_bundle("bt2-tts", bundle));
    REQUIRE(bundle.requires_license_acceptance);

    // The codec companion must be listed, or a -m auto user gets a model that
    // loads and cannot render audio.
    REQUIRE(e.companion_filename == "qwen3-tts-tokenizer-12hz.gguf");

    // CONTROL. Everything above would also pass if
    // crispasr_license_requires_acceptance() simply returned true for every
    // input — so prove it can say no. This is the pairing the "readout must be
    // able to report failure" rule exists for.
    REQUIRE_FALSE(crispasr_license_requires_acceptance("apache-2.0"));
    REQUIRE_FALSE(crispasr_license_requires_acceptance("CC-BY-4.0 — attribution required"));

    // SECOND CONTROL, on the tag parser rather than the predicate: the gate
    // keys on the FIRST WORD of the licence string. If someone reworded the
    // entry to lead with a permissive word and left "other" later in the
    // sentence, the gate would silently stop firing while the prose still read
    // as restrictive.
    REQUIRE_FALSE(crispasr_license_requires_acceptance("apache-2.0 (not other, despite the word other here)"));
}

TEST_CASE("registry: the oruk-fourier-2b non-commercial gate actually blocks", "[unit][registry][license]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("oruk-fourier-2b", e));
    REQUIRE(std::string(e.license).find("NON-COMMERCIAL") != std::string::npos);
    REQUIRE(std::string(e.license).find("oruk/oruk-fourier-2b") != std::string::npos);
    REQUIRE(crispasr_license_requires_acceptance(e.license));

    // The bundle -m auto reads must agree, or the gate is decorative.
    CrispasrRegistryBundle bundle;
    REQUIRE(crispasr_registry_default_bundle("oruk-fourier-2b", bundle));
    REQUIRE(bundle.requires_license_acceptance);

    // Blocks without acceptance, opens with the exact tag.
#ifdef _WIN32
    _putenv_s("CRISPASR_ACCEPT_LICENSE", "");
#else
    unsetenv("CRISPASR_ACCEPT_LICENSE");
#endif
    REQUIRE_FALSE(crispasr_license_accepted(e.license, ""));
    REQUIRE_FALSE(crispasr_license_accepted(e.license, "apache-2.0"));
    REQUIRE(crispasr_license_accepted(e.license, "cc-by-nc-4.0"));

    // Pinned to the published revision, never a moving branch.
    const std::string url = e.url;
    REQUIRE(url.find("/resolve/main/") == std::string::npos);
    const auto at = url.find("/resolve/");
    REQUIRE(at != std::string::npos);
    const std::string rev = url.substr(at + 9, url.find('/', at + 9) - (at + 9));
    REQUIRE(rev.size() == 40);
    REQUIRE(rev.find_first_not_of("0123456789abcdef") == std::string::npos);
    REQUIRE(e.filename == "oruk-fourier-2b-q4_k.gguf");
}

TEST_CASE("registry: odesa-1-mini is permissive and pinned", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("odesa-1-mini", e));
    REQUIRE(e.filename == "odesa-1-mini-q4_k.gguf");

    // Apache-2.0: -m auto must not ask for a licence acceptance.
    CrispasrRegistryBundle bundle;
    REQUIRE(crispasr_registry_default_bundle("odesa-1-mini", bundle));
    REQUIRE_FALSE(bundle.requires_license_acceptance);

    // Pinned to the published revision, never a moving branch.
    const std::string url = e.url;
    REQUIRE(url.find("https://huggingface.co/cstr/odesa-1-mini-GGUF/resolve/") == 0);
    REQUIRE(url.find("/resolve/main/") == std::string::npos);
    const auto at = url.find("/resolve/");
    const std::string rev = url.substr(at + 9, url.find('/', at + 9) - (at + 9));
    REQUIRE(rev.size() == 40);
    REQUIRE(rev.find_first_not_of("0123456789abcdef") == std::string::npos);
}

TEST_CASE("registry: audar-asr-v1-flash needs no acceptance and is pinned", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("audar-asr-v1-flash", e));
    REQUIRE(e.filename == "audar-asr-v1-flash-q8_0.gguf");

    // AudarAI Open License 1.0 has no use limits: -m auto must not ask for an acceptance.
    CrispasrRegistryBundle bundle;
    REQUIRE(crispasr_registry_default_bundle("audar-asr-v1-flash", bundle));
    REQUIRE_FALSE(bundle.requires_license_acceptance);

    // Pinned to the published revision, never a moving branch.
    const std::string url = e.url;
    REQUIRE(url.find("https://huggingface.co/cstr/audar-asr-v1-flash-GGUF/resolve/") == 0);
    REQUIRE(url.find("/resolve/main/") == std::string::npos);
    const auto at = url.find("/resolve/");
    const std::string rev = url.substr(at + 9, url.find('/', at + 9) - (at + 9));
    REQUIRE(rev.size() == 40);
    REQUIRE(rev.find_first_not_of("0123456789abcdef") == std::string::npos);
}

TEST_CASE("registry: thewhisper is permissive and pinned", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("thewhisper", e));
    REQUIRE(e.filename == "thewhisper-large-v3-turbo-q4_k.bin");

    // CC-BY-4.0: -m auto must not ask for a licence acceptance.
    CrispasrRegistryBundle bundle;
    REQUIRE(crispasr_registry_default_bundle("thewhisper", bundle));
    REQUIRE_FALSE(bundle.requires_license_acceptance);

    // Pinned to the published revision, never a moving branch.
    const std::string url = e.url;
    REQUIRE(url.find("https://huggingface.co/cstr/thewhisper-large-v3-turbo-GGML/resolve/") == 0);
    REQUIRE(url.find("/resolve/main/") == std::string::npos);
    const auto at = url.find("/resolve/");
    const std::string rev = url.substr(at + 9, url.find('/', at + 9) - (at + 9));
    REQUIRE(rev.size() == 40);
    REQUIRE(rev.find_first_not_of("0123456789abcdef") == std::string::npos);
}

TEST_CASE("registry: mtsidon brings its diarizer, both pinned", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("mtsidon", e));
    REQUIRE(e.filename == "mt-sidon-q8_0.gguf");
    REQUIRE(e.companion_filename == "Nemotron-3-Diarization.q8_0.gguf");
    for (const std::string& url : {e.url, e.companion_url}) {
        INFO(url);
        REQUIRE(url.find("/resolve/main/") == std::string::npos);
        const auto at = url.find("/resolve/");
        REQUIRE(at != std::string::npos);
        REQUIRE(url.find('/', at + 9) - (at + 9) == 40);
    }
    CrispasrRegistryBundle bundle;
    REQUIRE(crispasr_registry_default_bundle("mtsidon", bundle));
    REQUIRE(bundle.requires_license_acceptance);
    REQUIRE(bundle.artifacts.size() == 2);
}

TEST_CASE("registry: default bundle rejects unknown backends", "[unit][registry]") {
    CrispasrRegistryBundle bundle;
    REQUIRE_FALSE(crispasr_registry_default_bundle("nonexistent-backend-xyz", bundle));
}

TEST_CASE("registry: Melo V2 bundle uses the qualified discoverable BERT companion", "[unit][registry]") {
    CrispasrRegistryBundle bundle;
    REQUIRE(crispasr_registry_default_bundle("melotts", bundle));
    REQUIRE_FALSE(bundle.requires_license_acceptance);
    REQUIRE(bundle.license.find("Apache-2.0") != std::string::npos);
    REQUIRE(bundle.artifacts.size() == 2);
    REQUIRE(bundle.artifacts[0].filename == "melotts-en-v2-f16.gguf");
    REQUIRE(bundle.artifacts[1].filename == "bert-base-uncased.gguf");
    for (const auto& artifact : bundle.artifacts) {
        REQUIRE(artifact.url.find("/resolve/35522347b1bed9a913d6894803c5cab929ae42a5/") != std::string::npos);
    }
}

TEST_CASE("registry: every default bundle starts with its lookup result", "[unit][registry]") {
    for (int i = 0; i < crispasr_registry_count(); ++i) {
        CrispasrRegistryEntry entry;
        REQUIRE(crispasr_registry_get_at(i, entry));

        CrispasrRegistryEntry canonical;
        REQUIRE(crispasr_registry_lookup(entry.backend, canonical));
        CrispasrRegistryBundle bundle;
        REQUIRE(crispasr_registry_default_bundle(entry.backend, bundle));
        REQUIRE_FALSE(bundle.artifacts.empty());
        REQUIRE(bundle.backend == canonical.backend);
        REQUIRE(bundle.license == canonical.license);
        REQUIRE(bundle.requires_license_acceptance == crispasr_license_requires_acceptance(canonical.license));
        REQUIRE(bundle.artifacts[0].kind == CrispasrRegistryArtifactKind::Primary);
        REQUIRE(bundle.artifacts[0].filename == canonical.filename);
        REQUIRE(bundle.artifacts[0].url == canonical.url);
        REQUIRE(bundle.artifacts[0].approx_size == canonical.approx_size);
        if (!canonical.companion_filename.empty()) {
            REQUIRE(bundle.artifacts.size() >= 2);
            REQUIRE(bundle.artifacts[1].kind == CrispasrRegistryArtifactKind::Companion);
            REQUIRE(bundle.artifacts[1].filename == canonical.companion_filename);
            REQUIRE(bundle.artifacts[1].url == canonical.companion_url);
            REQUIRE(bundle.artifacts[1].approx_size == canonical.companion_approx_size);
        }
    }
}

TEST_CASE("registry: parakeet entry has correct filename", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup("parakeet", e);
    REQUIRE(found);
    REQUIRE(std::string(e.filename).find("parakeet") != std::string::npos);
}

TEST_CASE("registry: haas-ja has entry (#561)", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("haas", e));
    REQUIRE(std::string(e.filename) == "haas-ja-v1.5-q8_0.gguf");
    REQUIRE(crispasr_registry_lookup("haas-ja", e));
    REQUIRE(std::string(e.filename) == "haas-ja-v1.5-q8_0.gguf");
    REQUIRE(crispasr_registry_lookup("haas-ja", e, "q4_k"));
    REQUIRE(std::string(e.filename) == "haas-ja-v1.5-q4_k.gguf");
    REQUIRE(crispasr_registry_lookup("haas-ja", e, "f16"));
    REQUIRE(std::string(e.filename) == "haas-ja-v1.5-f16.gguf");
    for (const char* alias : {"haas-asr", "haas_asr", "haas_ja"}) {
        INFO(alias);
        REQUIRE(crispasr_registry_lookup(alias, e));
        REQUIRE(e.filename == "haas-ja-v1.5-q8_0.gguf");
        REQUIRE(crispasr_registry_lookup(alias, e, "q4_k"));
        REQUIRE(e.filename == "haas-ja-v1.5-q4_k.gguf");
    }
}

TEST_CASE("registry: mimo-asr has entry (added in #63)", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup("mimo-asr", e);
    REQUIRE(found);
    REQUIRE(std::string(e.filename).find("mimo-asr") != std::string::npos);
}

TEST_CASE("registry: omniasr has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup("omniasr", e);
    REQUIRE(found);
}

TEST_CASE("registry: omniasr-300m has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup("omniasr-300m", e);
    REQUIRE(found);
    REQUIRE(std::string(e.filename).find("300m") != std::string::npos);
}

TEST_CASE("registry: omniasr-llm has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup("omniasr-llm", e);
    REQUIRE(found);
}

TEST_CASE("registry: omniasr-llm-1b has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup("omniasr-llm-1b", e);
    REQUIRE(found);
    REQUIRE(std::string(e.filename).find("1b") != std::string::npos);
}

TEST_CASE("registry: granite-4.1 has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup("granite-4.1", e);
    REQUIRE(found);
    REQUIRE(std::string(e.filename).find("granite") != std::string::npos);
}

TEST_CASE("registry: Granite5 defaults to qualified Q4 and preserves explicit F16", "[unit][registry][granite5]") {
    CrispasrRegistryEntry entry;
    REQUIRE(crispasr_registry_lookup("granite", entry));
    REQUIRE(entry.filename == "granite-speech-5.0-2b-q4_k.gguf");
    REQUIRE(entry.license == "Apache-2.0");
    REQUIRE(entry.url.find("/granite-speech-5.0-2b-GGUF/resolve/") != std::string::npos);
    REQUIRE(entry.url.find("/resolve/main/") == std::string::npos);
    REQUIRE_FALSE(entry.approx_size.empty());
    const std::string default_url = entry.url;
    for (const char* quant : {"q4_k", "f16"}) {
        REQUIRE(crispasr_registry_lookup("granite", entry, quant));
        REQUIRE(entry.filename == std::string("granite-speech-5.0-2b-") + quant + ".gguf");
        REQUIRE_FALSE(entry.approx_size.empty());
        REQUIRE(crispasr_registry_lookup_by_filename(entry.filename, entry));
        REQUIRE(entry.backend == "granite");
        if (std::string(quant) == "f16")
            REQUIRE(entry.url.find("/resolve/701f5529d8459412cc1b6053b5880c630125b138/") != std::string::npos);
        else
            REQUIRE(entry.url == default_url);
    }
    for (const char* quant : {"q8_0", "q6_k", "q5_k", "q2_k", "bf16", "f32"}) {
        REQUIRE_FALSE(crispasr_registry_lookup("granite", entry, quant));
        REQUIRE_FALSE(crispasr_registry_lookup_by_filename("granite-speech-5.0-2b-f16.gguf", entry, quant));
        REQUIRE_FALSE(
            crispasr_registry_lookup_by_filename(std::string("granite-speech-5.0-2b-") + quant + ".gguf", entry));
    }
    REQUIRE(crispasr_registry_lookup("granite-4.1", entry, "q4_k"));
    REQUIRE(entry.filename == "granite-speech-4.1-2b-q4_k.gguf");
    REQUIRE(crispasr_registry_lookup_by_filename("granite-speech-4.0-1b-q4_k.gguf", entry));
    REQUIRE(entry.url.find("/granite-speech-4.0-1b-GGUF/") != std::string::npos);
    int profiles = 0;
    for (int i = 0; i < crispasr_registry_count(); ++i) {
        REQUIRE(crispasr_registry_get_at(i, entry));
        if (entry.filename.find("granite-speech-5.0-2b-") != 0)
            continue;
        ++profiles;
        REQUIRE(crispasr_registry_get_at(i, entry, "q4_k"));
        REQUIRE(entry.filename == "granite-speech-5.0-2b-q4_k.gguf");
        REQUIRE(crispasr_registry_get_at(i, entry, "f16"));
        REQUIRE(entry.filename == "granite-speech-5.0-2b-f16.gguf");
        REQUIRE_FALSE(crispasr_registry_get_at(i, entry, "q8_0"));
        REQUIRE_FALSE(crispasr_registry_get_at(i, entry, "q6_k"));
    }
    REQUIRE(profiles == 2);
}

TEST_CASE("registry: Granite5 downloads the complete pinned legal bundle", "[unit][registry][granite5]") {
    CrispasrRegistryBundle bundle;
    REQUIRE(crispasr_registry_default_bundle("granite", bundle));
    REQUIRE(bundle.license == "Apache-2.0");
    REQUIRE_FALSE(bundle.requires_license_acceptance);
    REQUIRE(bundle.artifacts.size() == 6);
    REQUIRE(bundle.artifacts.front().filename == "granite-speech-5.0-2b-q4_k.gguf");
    REQUIRE(bundle.artifacts.front().kind == CrispasrRegistryArtifactKind::Primary);
    const std::string primary_url = bundle.artifacts.front().url;
    const std::string release_prefix = primary_url.substr(0, primary_url.rfind('/') + 1);
    const char* names[] = {"LICENSE", "LICENSE-RECIPE.txt", "NOTICE", "original-publisher-README.md",
                           "validation-evidence.json"};
    for (size_t i = 1; i < bundle.artifacts.size(); ++i) {
        const auto& artifact = bundle.artifacts[i];
        REQUIRE(artifact.kind == CrispasrRegistryArtifactKind::Extra);
        REQUIRE(artifact.filename == std::string("granite-speech-5.0-2b/") + names[i - 1]);
        REQUIRE(artifact.url.find("/granite-speech-5.0-2b-GGUF/resolve/") != std::string::npos);
        REQUIRE(artifact.url.find("/resolve/main/") == std::string::npos);
        REQUIRE(artifact.url == release_prefix + names[i - 1]);
    }
}

TEST_CASE("resolver: cached F16 cannot satisfy the Granite5 Q4 default", "[unit][registry][granite5]") {
    const std::filesystem::path cache = "test-registry-granite5-cache";
    const std::string f16 = "granite-speech-5.0-2b-f16.gguf";
    const std::string q4 = "granite-speech-5.0-2b-q4_k.gguf";
    std::filesystem::create_directories(cache);
    {
        std::ofstream fixture(cache / f16, std::ios::binary);
        fixture << "fixture";
    }
    CHECK(crispasr_resolve_model(q4, "granite", true, cache.string(), false) == q4);
    CrispasrRegistryEntry entry;
    REQUIRE(crispasr_registry_lookup("granite", entry));
    CHECK(entry.filename == q4);
    CHECK_FALSE(std::filesystem::exists(cache / entry.filename));
    // Inspect the cache with the default's exact quant; auto-resolution can
    // fetch model/notice files and does not belong in a model-free unit test.
    CHECK_FALSE(crispasr_find_cached_model(entry, cache.string(), "q4_k"));
    CHECK(crispasr_find_cached_model(entry, cache.string(), "f16"));
    CHECK(entry.filename == f16);
    CHECK(crispasr_resolve_model(f16, "granite", true, cache.string(), false) == (cache / f16).string());
    for (const char* rejected : {"q8_0", "q6_k"}) {
        CHECK_FALSE(crispasr_find_cached_model(entry, cache.string(), rejected));
        CHECK(crispasr_resolve_model("auto", "granite", true, cache.string(), false, rejected).empty());
    }
    {
        std::ofstream fixture(cache / q4, std::ios::binary);
        fixture << "qualified Q4 cache fixture";
    }
    CHECK(crispasr_find_cached_model(entry, cache.string(), "q4_k"));
    CHECK(entry.filename == q4);
    CHECK(crispasr_find_cached_model(entry, cache.string(), "f16"));
    CHECK(entry.filename == f16);
    std::filesystem::remove(cache / q4);
    std::filesystem::remove(cache / f16);
    std::filesystem::remove(cache);
}

TEST_CASE("registry: gemma4-e2b has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup("gemma4-e2b", e);
    REQUIRE(found);
}

TEST_CASE("registry: vibevoice has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup("vibevoice", e);
    REQUIRE(found);
}

TEST_CASE("registry: vibevoice streaming resolves the validated Q4", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("vibevoice-streaming", e));
    REQUIRE(e.filename == "vibevoice-asr-streaming-1.5b-q4_k.gguf");
    REQUIRE(e.url.find("vibevoice-asr-streaming-1.5b-GGUF") != std::string::npos);
}

TEST_CASE("registry: wav2vec2 aligner aliases resolve", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("wav2vec2-aligner", e));
    REQUIRE(e.backend == "wav2vec2-aligner");
    REQUIRE(e.filename.find("wav2vec2") != std::string::npos);

    REQUIRE(crispasr_registry_lookup("wav2vec2-aligner-en", e));
    REQUIRE(e.filename == "wav2vec2-xlsr-en-q4_k.gguf");

    REQUIRE(crispasr_registry_lookup("wav2vec2-aligner-de", e));
    REQUIRE(e.filename.find("german") != std::string::npos);

    for (const auto& [alias, filename_part] : {
             std::pair{"wav2vec2-aligner-fr", "french"},
             std::pair{"wav2vec2-aligner-es", "spanish"},
             std::pair{"wav2vec2-aligner-it", "italian"},
             std::pair{"wav2vec2-aligner-ja", "japanese"},
             std::pair{"wav2vec2-aligner-zh", "chinese-zh-cn"},
             std::pair{"wav2vec2-aligner-nl", "dutch"},
             std::pair{"wav2vec2-aligner-uk", "uk-with-small-lm"},
             std::pair{"wav2vec2-aligner-pt", "portuguese"},
             std::pair{"wav2vec2-aligner-ar", "arabic"},
             std::pair{"wav2vec2-aligner-cs", "cs-250"},
         }) {
        REQUIRE(crispasr_registry_lookup(alias, e));
        REQUIRE(std::string(e.filename).find(filename_part) != std::string::npos);
        REQUIRE(e.backend == alias);
    }
}

TEST_CASE("registry: preferred quant rewrites primary filename", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup("chatterbox", e, "q4_k");
    REQUIRE(found);
    REQUIRE(e.filename == "chatterbox-v3-t3-q4_k.gguf");
}

TEST_CASE("registry: companion quant can be resolved independently", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup("chatterbox", e, "q4_k");
    REQUIRE(found);
    REQUIRE(e.companion_filename == "chatterbox-v3-s3gen-q4_k.gguf");
}

TEST_CASE("registry: non-quantized companion remains unchanged", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup("qwen3-tts", e, "q4_k");
    REQUIRE(found);
    REQUIRE(e.companion_filename == "qwen3-tts-tokenizer-12hz.gguf");
}

TEST_CASE("registry: companion filename lookup resolves the companion entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup_by_filename("qwen3-tts-tokenizer-12hz.gguf", e);
    REQUIRE(found);
    REQUIRE(e.backend == "qwen3-tts");
    REQUIRE(e.filename == "qwen3-tts-tokenizer-12hz.gguf");
    REQUIRE(e.url.find("qwen3-tts-tokenizer-12hz-GGUF") != std::string::npos);
}

TEST_CASE("registry: quantized companion filename lookup preserves the requested quant", "[unit][registry]") {
    CrispasrRegistryEntry e;
    bool found = crispasr_registry_lookup_by_filename("qwen3-tts-tokenizer-12hz-q8_0.gguf", e);
    REQUIRE(found);
    REQUIRE(e.backend == "qwen3-tts");
    REQUIRE(e.filename == "qwen3-tts-tokenizer-12hz-q8_0.gguf");
    REQUIRE(e.url.find("qwen3-tts-tokenizer-12hz-q8_0.gguf") != std::string::npos);
}

// ── companion_approx_size (#146 / #148) ──────────────────────────────

TEST_CASE("registry: companion_approx_size populated for mimo-asr", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("mimo-asr", e));
    REQUIRE(!e.companion_filename.empty());
    REQUIRE(!e.companion_approx_size.empty());
    REQUIRE(e.companion_approx_size != e.approx_size); // tokenizer != LM size
    REQUIRE(e.companion_approx_size.find("MB") != std::string::npos);
}

TEST_CASE("registry: companion_approx_size populated for qwen3-tts", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("qwen3-tts", e));
    REQUIRE(!e.companion_approx_size.empty());
    REQUIRE(e.companion_approx_size != e.approx_size);
}

TEST_CASE("registry: companion_approx_size populated for orpheus", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("orpheus", e));
    REQUIRE(!e.companion_approx_size.empty());
    REQUIRE(e.companion_approx_size != e.approx_size);
}

TEST_CASE("registry: companion_approx_size populated for chatterbox", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("chatterbox", e));
    REQUIRE(!e.companion_approx_size.empty());
    REQUIRE(e.companion_approx_size != e.approx_size);
}

TEST_CASE("registry: chatterbox family keeps multilingual and finetunes separate", "[unit][registry]") {
    CrispasrRegistryEntry e;

    REQUIRE(crispasr_registry_lookup("chatterbox", e));
    REQUIRE(e.filename == "chatterbox-v3-t3-q8_0.gguf");
    REQUIRE(e.companion_filename == "chatterbox-v3-s3gen-q8_0.gguf");

    REQUIRE(crispasr_registry_lookup("kartoffelbox-turbo", e));
    REQUIRE(e.filename.find("kartoffelbox-turbo-t3") != std::string::npos);
    REQUIRE(e.companion_filename == "chatterbox-turbo-s3gen-f16.gguf");

    REQUIRE(crispasr_registry_lookup("chatterbox-finnish-nano", e));
    REQUIRE(e.filename == "chatterbox-finnish-nano-v0.1.3-t3-q8_0.gguf");
    REQUIRE(e.url.find("JJarvinen/chatterbox-finnish-nano-GGUF") != std::string::npos);
    REQUIRE(e.companion_filename == "chatterbox-turbo-s3gen-q8_0.gguf");

    REQUIRE(crispasr_registry_lookup("lahgtna-chatterbox", e));
    REQUIRE(e.filename == "chatterbox-t3-f16.gguf");
    REQUIRE(e.companion_filename == "chatterbox-s3gen-q8_0.gguf");
}

TEST_CASE("registry: companion_approx_size empty for backends without companion", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("whisper", e));
    REQUIRE(e.companion_filename.empty());
    REQUIRE(e.companion_approx_size.empty());
}

TEST_CASE("registry: companion filename lookup uses companion size, not LM size (#146)", "[unit][registry]") {
    CrispasrRegistryEntry e;
    // Look up mimo-tokenizer by filename — should get the tokenizer's
    // size (~395 MB), not the LM's size (~4.2 GB).
    REQUIRE(crispasr_registry_lookup_by_filename("mimo-tokenizer-q4_k.gguf", e));
    REQUIRE(e.approx_size.find("MB") != std::string::npos);
    REQUIRE(e.approx_size.find("GB") == std::string::npos); // must NOT be the LM's 4.2 GB
}

TEST_CASE("registry: qwen3-tts tokenizer filename lookup uses companion size (#146)", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup_by_filename("qwen3-tts-tokenizer-12hz.gguf", e));
    // The tokenizer is ~60 MB, the LM is ~986 MB. The size should
    // reflect the tokenizer, not the LM.
    REQUIRE(e.approx_size.find("60") != std::string::npos);
}

TEST_CASE("registry: all entries with companions have companion_approx_size set", "[unit][registry]") {
    const int n = crispasr_registry_count();
    for (int i = 0; i < n; ++i) {
        CrispasrRegistryEntry e;
        if (!crispasr_registry_get_at(i, e))
            continue;
        if (!e.companion_filename.empty()) {
            REQUIRE(!e.companion_approx_size.empty());
        }
    }
}

// ── #152: fill() robustness — no entry may crash on lookup ──────────

TEST_CASE("registry: every entry fills without crash (#152)", "[unit][registry]") {
    // The SIGSEGV in #152 was heap corruption, but this test ensures
    // fill() handles every Entry in the static table without tripping
    // on NULL fields or malformed strings.
    const int n = crispasr_registry_count();
    REQUIRE(n > 0);
    for (int i = 0; i < n; ++i) {
        CrispasrRegistryEntry e;
        bool ok = crispasr_registry_get_at(i, e);
        REQUIRE(ok);
        REQUIRE(!e.backend.empty());
        REQUIRE(!e.filename.empty());
        REQUIRE(!e.url.empty());
        REQUIRE(!e.approx_size.empty());
        // companion fields: either both set or both empty
        REQUIRE((e.companion_filename.empty() == e.companion_url.empty()));
    }
}

TEST_CASE("registry: fill with preferred quant does not crash on any entry (#152)", "[unit][registry]") {
    const int n = crispasr_registry_count();
    for (int i = 0; i < n; ++i) {
        CrispasrRegistryEntry e;
        // Exercise the quant-rewriting path for every entry
        crispasr_registry_get_at(i, e);
        CAPTURE(e.backend, e.filename);
        CrispasrRegistryEntry eq;
        const bool found = crispasr_registry_lookup(e.backend, eq, "q4_k");
        if (e.backend == "nemotron" || e.backend == "voice-isolator-realtime" || e.backend == "mtsidon" ||
            e.backend == "moss-diarize-ja-nsfw" || e.backend == "piper" || e.backend == "tiny-voca" ||
            e.backend == "tinyasr" || e.backend == "tinyasr-ko" || e.backend == "zonos3") {
            // These profiles have no qualified Q4_K artifact. tiny-voca publishes
            // F16 (default), the guard Q4_0 recipe and F32 only (a q4_k request
            // is the SAME guard file bytes as q4_0 — docs/tts.md — so it is not
            // a separate artifact).
            REQUIRE_FALSE(found);
            continue;
        }
        REQUIRE(found);
        REQUIRE(!eq.backend.empty());
        REQUIRE(!eq.filename.empty());
    }
}

// ── v0.7.0 new backends: verify they exist in the registry ──────────

TEST_CASE("registry: zonos has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("zonos", e));
    REQUIRE(e.filename.find("zonos") != std::string::npos);
}

TEST_CASE("registry: kugelaudio has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("kugelaudio", e));
}

TEST_CASE("registry: melotts has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("melotts", e));
}

TEST_CASE("registry: cosyvoice3-tts has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("cosyvoice3-tts", e));
}

// The CLI / kaggle benchmark pass the short `--backend cosyvoice3` alias to
// `-m auto`; the registry must resolve it to the canonical `cosyvoice3-tts`
// entry via the `-tts`-suffix fallback (else `-m auto` fails instantly with
// "no default model registered" — full-backend-sweep cosyvoice3 FAIL).
TEST_CASE("registry: cosyvoice3 short alias resolves via -tts fallback", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("cosyvoice3", e));
    REQUIRE(e.filename == "cosyvoice3-llm-q4_k.gguf");
}

// #334: upstream ships a second talker (llm.rl.pt, RL-tuned). It is the same
// engine with a different LLM GGUF, so the alias must resolve to the RL file
// while pulling the SAME flow/HiFT/CAMPPlus/s3tok/voices companions — a copy
// of the base row that forgot to swap `filename` would silently hand the user
// the base talker under the RL name.
TEST_CASE("registry: cosyvoice3-tts-rl swaps only the talker", "[unit][registry]") {
    CrispasrRegistryEntry base;
    CrispasrRegistryEntry rl;
    REQUIRE(crispasr_registry_lookup("cosyvoice3-tts", base));
    REQUIRE(crispasr_registry_lookup("cosyvoice3-tts-rl", rl));
    REQUIRE(rl.filename == "cosyvoice3-llm-rl-q4_k.gguf");
    REQUIRE(rl.filename != base.filename);
    REQUIRE(rl.url != base.url);
    // Companion (flow) is shared, not a second copy under a new name.
    REQUIRE(rl.companion_filename == base.companion_filename);
    REQUIRE(rl.companion_url == base.companion_url);
}

TEST_CASE("registry: dia has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("dia", e));
}

TEST_CASE("registry: f5-tts has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("f5-tts", e));
}

TEST_CASE("registry: bark has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("bark", e));
}

TEST_CASE("registry: piper has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("piper", e));
    CHECK(e.filename == "piper-en_GB-cori-hifitts-20261228-medium-f16.gguf");
    CHECK(e.url.find("e1c43ca8996facbc317bc8f058f27c09e6d4a5fa/piper-en_GB-cori-medium-f16.gguf") != std::string::npos);
    CHECK_FALSE(crispasr_registry_lookup("piper", e, "q4_k"));
    for (const char* held : {"piper-en_US-lessac-medium-f16.gguf", "piper-de_DE-thorsten-medium-f16.gguf",
                             "piper-de_DE-thorsten-high-f16.gguf", "piper-de_DE-kerstin-low-f16.gguf",
                             "piper-de_DE-karlsson-low-f16.gguf", "piper-en_US-libritts_r-medium-f16.gguf"}) {
        CHECK_FALSE(crispasr_registry_lookup_by_filename(held, e));
        CHECK(crispasr_registry_blocks_default_fallback(held));
    }
}

TEST_CASE("resolver: exact unregistered Piper voice wins over backend default (#397)", "[unit][registry]") {
    const std::filesystem::path cache = "test-registry-piper-cache";
    const std::string filename = "piper-en_GB-cori-medium-f16.gguf";
    std::filesystem::create_directories(cache);
    {
        std::ofstream fixture(cache / filename, std::ios::binary);
        fixture << "fixture";
    }

    const std::string resolved = crispasr_resolve_model(filename, "piper", /*quiet=*/true, cache.string(),
                                                        /*allow_download=*/false);
    CHECK(resolved == (cache / filename).string());
    CHECK(resolved.find("lessac") == std::string::npos);

    std::filesystem::remove(cache / filename);
    std::filesystem::remove(cache);
}

TEST_CASE("registry: csm (sesame) has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("csm", e));
}

TEST_CASE("registry: pocket-tts has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("pocket-tts", e));
}

TEST_CASE("registry: Pocket-TTS language checkpoints are wired", "[unit][registry]") {
    const std::pair<const char*, const char*> variants[] = {
        {"pocket-tts-de", "pocket-tts-german-q8_0.gguf"},     {"pocket-tts-es", "pocket-tts-spanish-q8_0.gguf"},
        {"pocket-tts-it", "pocket-tts-italian-q8_0.gguf"},    {"pocket-tts-pt", "pocket-tts-portuguese-q8_0.gguf"},
        {"pocket-tts-fr", "pocket-tts-french_24l-q8_0.gguf"},
    };
    for (const auto& [backend, filename] : variants) {
        CAPTURE(backend);
        CrispasrRegistryEntry e;
        REQUIRE(crispasr_registry_lookup(backend, e));
        REQUIRE(e.filename == filename);
        REQUIRE(e.url.find("cstr/pocket-tts-GGUF") != std::string::npos);
    }
}

TEST_CASE("registry: speecht5 has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("speecht5", e));
    REQUIRE(e.companion_filename == "speecht5-speaker.bin"); // speecht5_tts_init looks for this name
}

TEST_CASE("registry: fastpitch has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("fastpitch", e));
}

TEST_CASE("registry: parler-tts has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("parler-tts", e));
}

TEST_CASE("registry: voxcpm2-tts has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("voxcpm2-tts", e));
}

TEST_CASE("registry: moss-audio has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("moss-audio", e));
}

TEST_CASE("registry: gigaam-v4 has a pinned entry; gigaam stays v3", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("gigaam-v4", e));
    REQUIRE(e.filename == "gigaam-v4-e2e-rnnt-q8_0.gguf");
    REQUIRE(e.url.find("/resolve/e871032515f71694ac45ee2cc9e1790ec58a718f/") != std::string::npos);
    REQUIRE(crispasr_registry_lookup("gigaam", e));
    REQUIRE(e.filename == "gigaam-v3-e2e-rnnt-q8_0.gguf");
}

TEST_CASE("registry: gigaam-multilingual-v2 has a pinned entry under both names", "[unit][registry]") {
    for (const char* name : {"gigaam-multilingual-v2", "gigaam-mlv2"}) {
        CrispasrRegistryEntry e;
        REQUIRE(crispasr_registry_lookup(name, e));
        REQUIRE(e.filename == "gigaam-multilingual-v2-e2e-rnnt-q8_0.gguf");
        REQUIRE(e.url.find("/resolve/16115dad78d959ab725350a294f58dd20fb3eaa1/") != std::string::npos);
    }
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("gigaam", e));
    REQUIRE(e.filename == "gigaam-v3-e2e-rnnt-q8_0.gguf");
}

TEST_CASE("registry: parakeet-redux defaults to the pinned lossless Q2_0", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("parakeet-redux", e));
    REQUIRE(e.filename == "parakeet-redux-q2_0.gguf");
    REQUIRE(e.url.find("/resolve/da54375705b594a5b8bedc0d36b75f068bd66e12/") != std::string::npos);
    // An explicit quant still finds the published Q4_K / Q8_0 siblings.
    REQUIRE(crispasr_registry_lookup("parakeet-redux", e, "q4_k"));
    REQUIRE(e.filename == "parakeet-redux-q4_k.gguf");
}

TEST_CASE("registry: jais-asr has a pinned Q4_K entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("jais-asr", e));
    REQUIRE(e.filename == "jais-asr-q4_k.gguf");
    REQUIRE(e.url.find("/resolve/94219ce6fdadbfead058824730a727d89c15dd25/") != std::string::npos);
}

TEST_CASE("registry: confucius4-r2t2 is pinned to the published Q4_K revision", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("confucius4-r2t2", e));
    REQUIRE(e.filename == "confucius4-r2t2-q4_k.gguf");
    REQUIRE(e.url.find("/resolve/4daf5d9602fbb044c30ee40b6170f5d43c36ee85/") != std::string::npos);
    REQUIRE(std::string(e.license).find("NetEase Youdao") != std::string::npos);
}

TEST_CASE("registry: moss-transcribe has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("moss-transcribe", e));
}

TEST_CASE("registry: sensevoice has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("sensevoice", e));
}

TEST_CASE("registry: paraformer has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("paraformer", e));
}

TEST_CASE("registry: outetts has entry", "[unit][registry]") {
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("outetts", e));
}

TEST_CASE("registry: Index-Echo downloads a matching pair and source VAD", "[unit][registry]") {
    CrispasrRegistryBundle bundle;
    REQUIRE(crispasr_registry_default_bundle("index-echo", bundle));
    REQUIRE_FALSE(bundle.requires_license_acceptance);
    REQUIRE(bundle.artifacts.size() == 3);
    REQUIRE(bundle.artifacts[0].filename == "index-echo-2b-q8_0.gguf");
    REQUIRE(bundle.artifacts[1].filename == "index-echo-2b-decoder-q8_0.gguf");
    REQUIRE(bundle.artifacts[2].filename == "ggml-silero-v6.2.0.bin");
    CrispasrRegistryEntry entry;
    REQUIRE(crispasr_registry_lookup("index-echo", entry, "f16"));
    REQUIRE(entry.filename == "index-echo-2b-f16.gguf");
    REQUIRE(entry.companion_filename == "index-echo-2b-decoder-f16.gguf");
    REQUIRE(crispasr_registry_lookup_by_filename("index-echo-9b-f16.gguf", entry));
    REQUIRE(entry.backend == "index-echo");
    REQUIRE(entry.filename == "index-echo-9b-f16.gguf");
    REQUIRE(entry.companion_filename == "index-echo-9b-decoder-f16.gguf");
    REQUIRE(entry.url.find("/index-echo-9b-GGUF/") != std::string::npos);
    REQUIRE(entry.companion_url.find("/index-echo-9b-GGUF/") != std::string::npos);
    REQUIRE_FALSE(crispasr_license_requires_acceptance(entry.license));
}

TEST_CASE("registry: German Moonshine bundles own every companion", "[unit][registry]") {
    for (const auto& key : {"moonshine-streaming-tiny-de-onnx", "moonshine-streaming-small-de-onnx",
                            "moonshine-streaming-tiny-de-onnx-f32", "moonshine-streaming-small-de-onnx-f32"}) {
        CAPTURE(key);
        CrispasrRegistryBundle bundle;
        REQUIRE(crispasr_registry_default_bundle(key, bundle));
        REQUIRE(bundle.backend == key);
        REQUIRE(bundle.artifacts.size() == 8);
        REQUIRE(bundle.license == "MIT");
        REQUIRE_FALSE(bundle.requires_license_acceptance);
        for (const auto& artifact : bundle.artifacts) {
            REQUIRE(artifact.filename.find(std::string(key) + "/") == 0);
            REQUIRE(artifact.url.find("/resolve/main/") == std::string::npos);
        }
        const bool f32 = std::string(key).find("-f32") != std::string::npos;
        REQUIRE(bundle.artifacts.front().filename == std::string(key) + (f32 ? "/encoder.onnx" : "/encoder_int8.onnx"));
    }
}

TEST_CASE("registry: Base bundles download model-sized voices with notices (#555)", "[unit][registry]") {
    for (const auto& pair : {std::make_pair("qwen3-tts", "0.6b"), std::make_pair("qwen3-tts-1.7b-base", "1.7b")}) {
        CrispasrRegistryBundle bundle;
        REQUIRE(crispasr_registry_default_bundle(pair.first, bundle));
        CrispasrRegistryEntry entry;
        REQUIRE(crispasr_registry_lookup(pair.first, entry));
        REQUIRE(entry.license == "Apache-2.0");
        const std::string voice = std::string("qwen3-tts-voice-") + pair.second + "-designed.gguf";
        int companions = 0;
        for (const auto& item : bundle.artifacts) {
            REQUIRE(item.filename != "qwen3-tts-voice-default.gguf");
            if (item.filename.find("qwen3-tts-voice-") == 0) {
                REQUIRE(item.filename == voice);
                ++companions;
            }
            if (item.url.find("qwen3-tts-voices-GGUF/") != std::string::npos) {
                REQUIRE(item.url.find("/resolve/9ab96c5ba3022bd2ed46306ded0489a24096f8b5/") != std::string::npos);
                if (item.filename != voice)
                    ++companions;
            }
        }
        REQUIRE(companions == 5); // Matching pack, Apache/MIT/NOTICE and full provenance.
    }
}

TEST_CASE("registry: Japanese MOSS v1.1 offers only its two single-file profiles", "[unit][registry]") {
    CrispasrRegistryEntry entry;
    const std::string alias = "moss-diarize-ja-nsfw";
    const std::string stem = "moss-transcribe-diarize-ja-nsfw-v1.1-";
    REQUIRE(crispasr_registry_lookup(alias, entry));
    REQUIRE(entry.filename == stem + "q8_0.gguf");
    for (const std::string quant : {"f16", "q8_0"}) {
        const auto filename = stem + quant + ".gguf";
        REQUIRE(crispasr_registry_lookup(alias, entry, quant));
        REQUIRE(entry.filename == filename);
        REQUIRE(entry.url ==
                "https://huggingface.co/cstr/MOSS-Transcribe-Diarize-JA-NSFW-GGUF/resolve/main/" + filename);
        REQUIRE(entry.approx_size == (quant == "f16" ? "~1.82 GB" : "~1.41 GB"));
        REQUIRE(entry.license == "Apache-2.0");
        REQUIRE(entry.companion_filename.empty());
        REQUIRE(crispasr_registry_lookup_by_filename(filename, entry));
        REQUIRE(entry.backend == alias);
        REQUIRE_FALSE(crispasr_registry_lookup_by_filename(filename, entry, "q4_k"));
    }
    REQUIRE_FALSE(crispasr_registry_lookup(alias, entry, "q4_k"));
    REQUIRE(crispasr_registry_lookup("moss-diarize", entry));
    REQUIRE(entry.filename == "moss-transcribe-diarize-0.9b-q4_k.gguf");
}

TEST_CASE("resolver: unsupported Japanese MOSS quant cannot substitute the cached base model", "[unit][registry]") {
    const std::filesystem::path cache = "test-registry-moss-ja-cache";
    std::filesystem::create_directories(cache);
    const auto base = cache / "moss-transcribe-diarize-0.9b-q4_k.gguf";
    std::ofstream(base) << "cached original model";
    CHECK(crispasr_resolve_model("auto", "moss-diarize", true, cache.string(), false) == base.string());
    for (const std::string request : {"moss-diarize-ja-nsfw", "moss-transcribe-diarize-ja-nsfw-v1.1-q4_k.gguf"})
        CHECK(crispasr_resolve_model(request, "moss-diarize", true, cache.string(), false, "q4_k") == request);
    std::filesystem::remove(base);
    std::filesystem::remove(cache);
}

TEST_CASE("registry: LFM2-Audio brings the detokenizer that its speech needs", "[unit][registry][lfm2]") {
    CrispasrRegistryEntry entry;
    REQUIRE(crispasr_registry_lookup("lfm2-audio", entry));
    CHECK(entry.companion_filename == "lfm2-audio-1.5b-f16-detokenizer.gguf");
    REQUIRE(crispasr_registry_lookup_by_filename("lfm2-audio-1.5b-jp-q5_k.gguf", entry));
    CHECK(entry.companion_filename == "lfm2-audio-1.5b-jp-f16-detokenizer.gguf");
}

TEST_CASE("registry: tiny-voca defaults to F16 and pins the published GGUFs", "[unit][registry][tiny-voca]") {
    const std::string rev = "07a864d19b3adbe2b486c9d8602e40e2803f6510";
    CrispasrRegistryEntry e;
    REQUIRE(crispasr_registry_lookup("tiny-voca", e));
    REQUIRE(e.filename == "tiny-voca-f16.gguf");
    REQUIRE(e.url == "https://huggingface.co/cstr/tiny-voca-GGUF/resolve/" + rev + "/tiny-voca-f16.gguf");
    REQUIRE(e.approx_size == "~13.2 MB");
    REQUIRE(e.license.find("Apache-2.0") != std::string::npos);
    REQUIRE(e.companion_filename.empty());

    for (const char* alias : {"tiny-voca-f16", "tiny-voca-q4_0", "tiny-voca-f32"}) {
        CrispasrRegistryEntry a;
        REQUIRE(crispasr_registry_lookup(alias, a));
        REQUIRE(a.backend == alias);
        REQUIRE(a.filename == std::string(alias) + ".gguf");
        REQUIRE(a.url == "https://huggingface.co/cstr/tiny-voca-GGUF/resolve/" + rev + "/" + alias + ".gguf");
        REQUIRE(crispasr_registry_lookup_by_filename(a.filename, e));
        REQUIRE(e.url.find("/resolve/" + rev + "/") != std::string::npos);
    }

    // --model-quant selects the published files; unpublished quants are refused
    // instead of building a 404 URL.
    REQUIRE(crispasr_registry_lookup("tiny-voca", e, "q4_0"));
    REQUIRE(e.filename == "tiny-voca-q4_0.gguf");
    REQUIRE(e.url == "https://huggingface.co/cstr/tiny-voca-GGUF/resolve/" + rev + "/tiny-voca-q4_0.gguf");
    REQUIRE(e.approx_size == "~13.6 MB");
    REQUIRE(crispasr_registry_lookup("tiny-voca", e, "f32"));
    REQUIRE(e.filename == "tiny-voca-f32.gguf");
    REQUIRE(e.approx_size == "~22.2 MB");
    for (const char* quant : {"q8_0", "q6_k", "q4_k", "q5_k"}) {
        REQUIRE_FALSE(crispasr_registry_lookup("tiny-voca", e, quant));
    }
}
