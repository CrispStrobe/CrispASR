// chatterbox_s3gen_names.h — file names under which the S3Gen of a Chatterbox T3 is looked for.

#pragma once

#include <string>
#include <vector>

// Best match first. The name in the registry has to be among them: crispasr_run looks for that file
// next to the model and in the cache, and downloads nothing when it is there. An entry of the other
// family (a Turbo file opened as "chatterbox") does not fit the model.
inline std::vector<std::string> chatterbox_s3gen_names(bool turbo_like, const std::string& model,
                                                       const std::string& registry_name) {
    std::vector<std::string> names;
    if (!registry_name.empty() && (registry_name.find("turbo") != std::string::npos) == turbo_like)
        names.push_back(registry_name);
    if (turbo_like) {
        names.insert(names.end(), {"chatterbox-turbo-s3gen-f16.gguf", "chatterbox-turbo-s3gen-q8_0.gguf"});
        return names;
    }
    if (model.find("v3") != std::string::npos)
        names.insert(names.end(), {"chatterbox-v3-s3gen-q8_0.gguf", "chatterbox-v3-s3gen-f16.gguf"});
    names.insert(names.end(), {"chatterbox-s3gen-q8_0.gguf", "chatterbox-s3gen-f16.gguf"});
    return names;
}
