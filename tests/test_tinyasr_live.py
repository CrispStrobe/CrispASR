"""Model-free TinyASR Session revision checks using the production C ABI."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_session_utf8 import definition

ROOT = Path(__file__).resolve().parents[1]


class TinyAsrLiveTest(unittest.TestCase):
    def test_withdrawn_partial_clears_session_and_http(self):
        source = (ROOT / 'src/crispasr_c_api.cpp').read_text(encoding='utf-8')
        opener = source[source.index('CA_EXPORT crispasr_stream* crispasr_session_stream_open('):]
        code = r'''
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "src/core/tinyasr_sse.h"
#define CA_EXPORT extern "C"
struct whisper_context;
'''
        code += definition(source, 'struct crispasr_stream {') + ';\n'
        code += definition(source, 'static int crispasr_stream_publish(') + '\n'
        code += definition(source, 'CA_EXPORT int crispasr_stream_get_text(') + '\n'
        # Inject decoded revisions at Live's callback boundary. Keep the actual
        # Session branch so removing its opt-in to clears breaks this test.
        code += r'''
struct crispasr_session {
    std::string ask, hotwords, output;
    std::string* tinyasr_model = &output;
    int beam_size = 4;
};
namespace crispasr_tinyasr {
struct Live {
    std::string* output;
    Live(std::string* value, const std::string&, int, const std::string&) : output(value) {}
    bool reset(std::string&) { return true; }
    template<class Callback>
    bool append(const float*, int, bool flush, Callback update, std::string&) {
        update(*output, flush);
        return true;
    }
};
}
crispasr_stream* open_stream(crispasr_session* s) {
    std::string lang = "en";
'''
        code += definition(opener, 'if (s->tinyasr_model) {')
        code += r'''
    return nullptr;
}
int main() {
    crispasr_session session;
    std::unique_ptr<crispasr_stream> stream(open_stream(&session));
    std::string http;
    int64_t updates = 0;
    auto emit = [&](const std::string& text, bool flush) {
        const auto event = core_tinyasr::stream_update(http, text);
        if (event.changed) {
            http = event.replace ? event.text : http + event.text;
            ++updates;
        }
        session.output = text;
        assert(stream->append(nullptr, 0, flush) == int(event.changed));
        char actual[32];
        int64_t counter = -1;
        int n = crispasr_stream_get_text(stream.get(), actual, sizeof(actual), nullptr, nullptr, &counter);
        assert(n == int(http.size()) && actual == http && counter == updates);
    };
    emit("", false);
    emit("first draft", false);
    emit("", false);
    emit("", false);
    emit("replacement", false);
    emit("", true);
    assert(updates == 4 && http.empty());

    crispasr_stream other;
    assert(crispasr_stream_publish(&other, "keep") == 1);
    assert(crispasr_stream_publish(&other, "") == 0);
    assert(other.out_text == "keep" && other.decode_counter == 1);
}
'''
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp) / 'tinyasr-live'
            subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-I', str(ROOT),
                            '-x', 'c++', '-', '-o', str(binary)],
                           input=code, text=True, check=True, timeout=30)
            subprocess.run([binary], check=True, timeout=10)


if __name__ == '__main__':
    unittest.main()
