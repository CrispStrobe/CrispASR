#include "nemotron_fa_gguf.h"

#include <fstream>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 4)
        return 1;
    nemotron_fa::gguf_acoustic weights;
    std::string error;
    if (!weights.load(argv[1], 4, error)) {
        std::cerr << error << '\n';
        return 2;
    }
    std::ifstream input(argv[2], std::ios::binary | std::ios::ate);
    const std::streamoff size = input.tellg();
    if (!input || size <= 0 || size > std::streamoff(16000u * 120u * sizeof(float)) || size % sizeof(float))
        return 3;
    input.seekg(0);
    std::vector<float> audio(size_t(size) / sizeof(float));
    if (!input.read(reinterpret_cast<char*>(audio.data()), size))
        return 4;
    nemotron_fa::acoustic_output output;
    const std::string dir = argv[3];
    std::ofstream manifest(dir + "/stages.tsv");
    if (!manifest)
        return 5;
    const auto observer = [&](const std::string& name, int window, int rows, int width, const std::vector<float>& x) {
        const auto file = name + "." + std::to_string(window) + ".f32";
        std::ofstream f(dir + "/" + file, std::ios::binary);
        if (!f.write(reinterpret_cast<const char*>(x.data()), std::streamsize(x.size() * sizeof(float))) ||
            !(manifest << name << '\t' << window << '\t' << rows << '\t' << width << '\t' << file << '\n'))
            throw std::runtime_error("cannot persist observed stage");
        std::cout << name << ": " << rows << " x " << width << '\n';
    };
    if (!nemotron_fa::acoustic_forward(weights, audio, output, error, observer, 4)) {
        std::cerr << error << '\n';
        return 6;
    }
    std::cout << output.encoder_frames << " encoder frames; " << output.ctc_frames << " CTC frames\n";
    return 0;
}
