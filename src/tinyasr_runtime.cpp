#include "tinyasr_runtime.h"
#include "core/crispasr_env.h"
#ifndef CRISPASR_TINYASR_TZF_ONLY
#include "core/gguf_file.h"
#include "gguf.h"
#endif
#include "../examples/json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <utility>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace crispasr_tinyasr {
namespace {

std::filesystem::path utf8_path(const char* text) {
#if defined(__cpp_char8_t)
    return std::filesystem::path(std::u8string(text, text + std::strlen(text)));
#else
    return std::filesystem::u8path(text);
#endif
}

struct tinyasr_models;
struct tinyasr_file;
struct tinyasr_session;

struct Runtime {
#ifdef _WIN32
    HMODULE library = nullptr;
    auto symbol(const char* name) const { return GetProcAddress(library, name); }
#else
    void* library = nullptr;
    auto symbol(const char* name) const { return dlsym(library, name); }
#endif
    ~Runtime() {
        if (library) {
#ifdef _WIN32
            FreeLibrary(library);
#else
            dlclose(library);
#endif
        }
    }

    uint32_t (*version)() = nullptr;
    tinyasr_models* (*load_bytes)(const uint8_t*, size_t, const uint8_t*, size_t, char*, size_t) = nullptr;
    tinyasr_models* (*load_file)(const char*, const char*, char*, size_t) = nullptr;
    int (*set_para_file)(tinyasr_models*, const char*, char*, size_t) = nullptr;
    void (*free)(tinyasr_models*) = nullptr;
    void (*set_threads)(tinyasr_models*, uint32_t) = nullptr;
    uint32_t (*lang_count)(const tinyasr_models*) = nullptr;
    const char* (*lang)(const tinyasr_models*, uint32_t) = nullptr;
    tinyasr_file* (*file_new)(const tinyasr_models*, const char*, uint32_t, char*, size_t) = nullptr;
    void (*file_set_context)(tinyasr_file*, const char*, const char*, const char*, float) = nullptr;
    void (*file_push)(tinyasr_file*, const float*, size_t) = nullptr;
    void (*file_finish)(tinyasr_file*) = nullptr;
    const char* (*file_next)(tinyasr_file*) = nullptr;
    void (*file_free)(tinyasr_file*) = nullptr;
    tinyasr_session* (*session_new)(const tinyasr_models*, const char*, double (*)(), uint32_t, int, char*,
                                    size_t) = nullptr;
    void (*session_set_context)(tinyasr_session*, const char*, const char*, const char*, float) = nullptr;
    const char* (*session_push)(tinyasr_session*, const float*, size_t) = nullptr;
    const char* (*session_finish)(tinyasr_session*) = nullptr;
    void (*session_free)(tinyasr_session*) = nullptr;

    bool open(std::string& error) {
        const char* path = crispasr_env::get("CRISPASR_TINYASR_LIBRARY");
        if (!path || !*path) {
            error = "set CRISPASR_TINYASR_LIBRARY to the TinyASR C API shared library";
            return false;
        }
#ifdef _WIN32
        library = LoadLibraryW(utf8_path(path).c_str());
#else
        library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
        if (!library) {
            error = "could not load CRISPASR_TINYASR_LIBRARY";
#ifndef _WIN32
            if (const char* detail = dlerror()) {
                error += ": ";
                error += detail;
            }
#endif
            return false;
        }
#define LOAD(name)                                                                                                     \
    name = reinterpret_cast<decltype(name)>(symbol("tinyasr_" #name));                                                 \
    if (!name) {                                                                                                       \
        error = "TinyASR runtime is missing tinyasr_" #name;                                                           \
        return false;                                                                                                  \
    }
        LOAD(version)
        if (version() != 10) {
            error = "TinyASR C API version 10 is required";
            return false;
        }
        load_bytes = reinterpret_cast<decltype(load_bytes)>(symbol("tinyasr_load"));
        LOAD(load_file)
        LOAD(set_para_file)
        LOAD(free)
        LOAD(set_threads)
        LOAD(lang_count)
        LOAD(lang)
        LOAD(file_new)
        LOAD(file_set_context)
        LOAD(file_push)
        LOAD(file_finish)
        LOAD(file_next)
        LOAD(file_free)
        LOAD(session_new)
        LOAD(session_set_context)
        LOAD(session_push)
        LOAD(session_finish)
        LOAD(session_free)
#undef LOAD
        return true;
    }
};

using Json = nlohmann::json;

#ifndef CRISPASR_TINYASR_TZF_ONLY
struct BundleBytes {
    const uint8_t* data = nullptr;
    size_t size = 0;
};

BundleBytes bundle_bytes(const gguf_context* gguf, const core_gguf::detail::MappedFile& file, const char* name) {
    const auto tensor = gguf_find_tensor(gguf, name);
    if (tensor < 0 || gguf_get_tensor_type(gguf, tensor) != GGML_TYPE_I8)
        return {};
    const size_t base = gguf_get_data_offset(gguf);
    const size_t offset = gguf_get_tensor_offset(gguf, tensor);
    const size_t size = gguf_get_tensor_size(gguf, tensor);
    if (base > file.size || offset > file.size - base || size == 0 || size > file.size - base - offset)
        return {};
    return {static_cast<const uint8_t*>(file.base) + base + offset, size};
}

tinyasr_models* load_bundle(const Runtime& runtime, const char* path, const char* vad_path, char* detail,
                            size_t detail_size, std::string& error) {
    const auto close_file = [](FILE* file) { fclose(file); };
    std::unique_ptr<FILE, decltype(close_file)> stream(core_gguf::detail::open_read(path), close_file);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
        stream ? gguf_init_from_file_ptr(stream.get(), {true, nullptr}) : nullptr, gguf_free);
    const auto arch = gguf ? gguf_find_key(gguf.get(), "general.architecture") : -1;
    const auto version = gguf ? gguf_find_key(gguf.get(), "tinyasr.provider_bundle_version") : -1;
    if (arch < 0 || gguf_get_kv_type(gguf.get(), arch) != GGUF_TYPE_STRING ||
        std::strcmp(gguf_get_val_str(gguf.get(), arch), "tinyasr") != 0 || version < 0 ||
        gguf_get_kv_type(gguf.get(), version) != GGUF_TYPE_UINT32 || gguf_get_val_u32(gguf.get(), version) != 1 ||
        gguf_get_n_tensors(gguf.get()) != 2) {
        error = "expected a TinyASR provider-bundle GGUF; diagnostic weights require the native graph probe";
        return nullptr;
    }
    if (!runtime.load_bytes) {
        error = "TinyASR runtime is missing tinyasr_load for GGUF provider bundles";
        return nullptr;
    }
    const core_gguf::detail::MappedFile file(path);
    if (!file.ok) {
        error = "could not map TinyASR GGUF provider bundle";
        return nullptr;
    }
    const auto recognizer = bundle_bytes(gguf.get(), file, "tinyasr.recognizer");
    const auto embedded_vad = bundle_bytes(gguf.get(), file, "tinyasr.vad");
    if (!recognizer.data || !embedded_vad.data) {
        error = "TinyASR GGUF bundle has invalid recognizer or VAD bytes";
        return nullptr;
    }
    if (vad_path && *vad_path) {
        const core_gguf::detail::MappedFile vad(vad_path);
        if (!vad.ok || !vad.size) {
            error = "could not map the TinyASR VAD override";
            return nullptr;
        }
        return runtime.load_bytes(recognizer.data, recognizer.size, static_cast<const uint8_t*>(vad.base), vad.size,
                                  detail, detail_size);
    }
    return runtime.load_bytes(recognizer.data, recognizer.size, embedded_vad.data, embedded_vad.size, detail,
                              detail_size);
}
#endif

std::string utf8_bytes(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return {reinterpret_cast<const char*>(text.data()), text.size()};
}

std::string lower(std::string text) {
    for (char& byte : text) {
        byte = static_cast<char>(std::tolower(static_cast<unsigned char>(byte)));
    }
    return text;
}

bool decode_words(const Json& words, int64_t limit_cs, Segment& segment) {
    if (!words.is_array())
        return false;
    for (const auto& word : words) {
        if (!word.is_object() || !word.contains("text") || !word["text"].is_string() || !word.contains("start") ||
            !word["start"].is_number() || !word.contains("end") || !word["end"].is_number()) {
            return false;
        }
        if (word.contains("join") && !word["join"].is_boolean())
            return false;
        const double start = word["start"].get<double>();
        const double end = word["end"].get<double>();
        if (!std::isfinite(start) || !std::isfinite(end) || start < 0 || end < start)
            return false;
        const auto text = word["text"].get<std::string>();
        if (text.empty())
            continue;
        if (!segment.text.empty() && segment.text.back() != '\n' && !word.value("join", false))
            segment.text += ' ';
        segment.text += text;
        if (text.find_first_not_of(" \r\n\t") != std::string::npos) {
            const auto time = [limit_cs](double seconds) {
                return static_cast<int64_t>(std::llround(std::min(seconds * 100.0, static_cast<double>(limit_cs))));
            };
            segment.words.push_back({text, time(start), time(end)});
        }
    }
    return true;
}

} // namespace

struct Model::State {
    Runtime runtime;
    tinyasr_models* models = nullptr;
    ~State() {
        if (models)
            runtime.free(models);
    }
};

Model::Model(std::unique_ptr<State> state) : state_(std::move(state)) {}
Model::~Model() = default;

bool Model::matches(const char* path) {
    if (!path)
        return false;
    std::ifstream input(utf8_path(path), std::ios::binary);
    char magic[4];
    if (!input.read(magic, sizeof(magic)))
        return false;
    if (magic[0] == 'T' && magic[1] == 'Z' && magic[2] == 'F' && magic[3] >= '1' && magic[3] <= '7')
        return true;
    const std::string name = lower(utf8_bytes(utf8_path(path).filename()));
    constexpr char suffix[] = ".tzf.gz";
    return static_cast<unsigned char>(magic[0]) == 0x1f && static_cast<unsigned char>(magic[1]) == 0x8b &&
           name.size() >= sizeof(suffix) - 1 &&
           name.compare(name.size() - (sizeof(suffix) - 1), sizeof(suffix) - 1, suffix) == 0;
}

std::shared_ptr<Model> Model::load(const char* path, int threads, std::string& error) {
    error.clear();
    if (!path || !*path) {
        error = "missing TinyASR pack path";
        return {};
    }
    const auto pack = utf8_path(path);
    if (lower(utf8_bytes(pack.extension())) == ".gz") {
        error = "decompress the TinyASR pack to .tzf before loading";
        return {};
    }
    auto state = std::make_unique<State>();
    if (!state->runtime.open(error))
        return {};
    const char* vad = crispasr_env::get("CRISPASR_TINYASR_VAD");
    const auto companion = utf8_bytes(pack.parent_path() / "silero_vad.onnx");
    char detail[512] = {};
#ifndef CRISPASR_TINYASR_TZF_ONLY
    std::ifstream input(pack, std::ios::binary);
    char magic[4] = {};
    const bool is_gguf = input.read(magic, sizeof(magic)) && std::memcmp(magic, "GGUF", sizeof(magic)) == 0;
    input.close();
    if (is_gguf)
        state->models = load_bundle(state->runtime, path, vad, detail, sizeof(detail), error);
    else
#endif
        state->models = state->runtime.load_file(path, vad && *vad ? vad : companion.c_str(), detail, sizeof(detail));
    if (!state->models) {
        if (error.empty())
            error = *detail ? detail : "could not load the TinyASR pack or Silero VAD";
        return {};
    }
    state->runtime.set_threads(state->models, static_cast<uint32_t>(std::max(1, threads)));
    if (const char* para = crispasr_env::get("CRISPASR_TINYASR_PARAGRAPHS"); para && *para) {
        if (!state->runtime.set_para_file(state->models, para, detail, sizeof(detail))) {
            error = *detail ? detail : "could not load the TinyASR paragraph model";
            return {};
        }
    }
    return std::shared_ptr<Model>(new Model(std::move(state)));
}

bool Model::language(const std::string& requested, std::string& resolved, std::string& error) const {
    const auto want = lower(requested);
    const auto count = state_->runtime.lang_count(state_->models);
    std::string supported;
    for (uint32_t i = 0; i < count; ++i) {
        const char* lang = state_->runtime.lang(state_->models, i);
        if (!lang)
            continue;
        if (lower(lang) == want || (count == 1 && (want.empty() || want == "auto"))) {
            resolved = lang;
            return true;
        }
        if (!supported.empty())
            supported += ", ";
        supported += lang;
    }
    error = "choose a language from this TinyASR pack: " + supported;
    return false;
}

bool Model::transcribe(const float* pcm, int samples, const std::string& requested, int beam,
                       const std::string& context, std::vector<Segment>& segments, std::string& error) const {
    if (!pcm || samples <= 0) {
        error = "expected nonempty 16 kHz PCM";
        return false;
    }
    std::string lang;
    if (!language(requested, lang, error))
        return false;
    const auto& rt = state_->runtime;
    char detail[512] = {};
    std::unique_ptr<tinyasr_file, decltype(rt.file_free)> file(
        rt.file_new(state_->models, lang.c_str(), static_cast<uint32_t>(std::max(beam, 0)), detail, sizeof(detail)),
        rt.file_free);
    if (!file) {
        error = *detail ? detail : "could not start TinyASR transcription";
        return false;
    }
    if (!context.empty())
        rt.file_set_context(file.get(), nullptr, nullptr, context.c_str(), 0.0f);
    std::vector<Segment> output;
    const auto limit_cs = (static_cast<int64_t>(samples) + 159) / 160;
    const auto drain = [&]() {
        while (const char* words = rt.file_next(file.get())) {
            Segment segment;
            if (!decode_words(Json::parse(words, nullptr, false), limit_cs, segment)) {
                error = "TinyASR returned malformed word timings";
                return false;
            }
            if (!segment.text.empty())
                output.push_back(std::move(segment));
        }
        return true;
    };
    for (int pos = 0; pos < samples;) {
        const int count = std::min(samples - pos, 16000);
        rt.file_push(file.get(), pcm + pos, static_cast<size_t>(count));
        if (!drain())
            return false;
        pos += count;
    }
    rt.file_finish(file.get());
    if (!drain())
        return false;
    segments = std::move(output);
    return true;
}

struct Live::State {
    std::shared_ptr<Model> model;
    std::string requested;
    std::string context;
    int beam;
    tinyasr_session* session = nullptr;
    int64_t samples = 0;
    Segment committed;
    bool finished = false;

    ~State() {
        if (session)
            model->state_->runtime.session_free(session);
    }
};

Live::Live(std::shared_ptr<Model> model, std::string language, int beam, std::string context)
    : state_(new State{std::move(model), std::move(language), std::move(context), beam, nullptr, 0, {}, false}) {}
Live::~Live() = default;

bool Live::reset(std::string& error) {
    auto& s = *state_;
    std::string lang;
    if (!s.model->language(s.requested, lang, error))
        return false;
    const auto& rt = s.model->state_->runtime;
    char detail[512] = {};
    auto* session = rt.session_new(s.model->state_->models, lang.c_str(), nullptr,
                                   static_cast<uint32_t>(std::max(s.beam, 0)), 0, detail, sizeof(detail));
    if (!session) {
        error = *detail ? detail : "could not start TinyASR streaming";
        return false;
    }
    if (s.session)
        rt.session_free(s.session);
    s.session = session;
    s.samples = 0;
    s.committed = {};
    s.finished = false;
    if (!s.context.empty())
        rt.session_set_context(s.session, nullptr, nullptr, s.context.c_str(), 0.0f);
    return true;
}

bool Live::append(const float* pcm, int samples, bool finish, const Callback& callback, std::string& error) {
    auto& s = *state_;
    if (!s.session || s.finished || samples < 0 || (samples > 0 && !pcm)) {
        error = "expected an open TinyASR stream and valid PCM";
        return false;
    }
    const auto& rt = s.model->state_->runtime;
    const auto accept = [&](const char* json) {
        if (!json)
            return false;
        const auto events = Json::parse(json, nullptr, false);
        if (!events.is_array())
            return false;
        const auto limit_cs = (s.samples + 159) / 160;
        for (const auto& event : events) {
            if (!event.is_object() || !event.contains("type") || !event["type"].is_string())
                return false;
            const auto& type = event["type"];
            if (type == "commit" || type == "replace") {
                if (type == "replace")
                    s.committed = {};
                if (!event.contains("words") || !decode_words(event["words"], limit_cs, s.committed))
                    return false;
            } else if (type == "partial") {
                auto reading = s.committed;
                for (const char* name : {"open", "tail"}) {
                    if (event.contains(name) && !decode_words(event[name], limit_cs, reading))
                        return false;
                }
                callback(reading.text, false);
            }
        }
        return true;
    };

    s.samples += samples;
    if ((samples && !accept(rt.session_push(s.session, pcm, static_cast<size_t>(samples)))) ||
        (finish && !accept(rt.session_finish(s.session)))) {
        s.finished = true;
        error = "TinyASR returned malformed live events";
        return false;
    }
    if (finish) {
        s.finished = true;
        callback(s.committed.text, true);
    }
    return true;
}

} // namespace crispasr_tinyasr
