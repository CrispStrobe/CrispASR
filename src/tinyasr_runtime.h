#pragma once

#include "crispasr.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace crispasr_tinyasr {

struct Word {
    std::string text;
    int64_t start_cs;
    int64_t end_cs;
};

struct Segment {
    std::string text;
    std::vector<Word> words;
};

class Live;

class CRISPASR_API Model {
public:
    static bool matches(const char* path);
    static std::shared_ptr<Model> load(const char* path, int threads, std::string& error);
    ~Model();

    bool language(const std::string& requested, std::string& resolved, std::string& error) const;
    bool transcribe(const float* pcm, int samples, const std::string& language, int beam, const std::string& context,
                    std::vector<Segment>& segments, std::string& error) const;

private:
    struct State;
    explicit Model(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
    friend class Live;
};

class CRISPASR_API Live {
public:
    using Callback = std::function<void(const std::string&, bool)>;

    Live(std::shared_ptr<Model> model, std::string language, int beam, std::string context);
    ~Live();
    bool reset(std::string& error);
    bool append(const float* pcm, int samples, bool finish, const Callback& callback, std::string& error);

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace crispasr_tinyasr
