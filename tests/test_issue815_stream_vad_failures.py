"""Issue #815: execute strict streaming callers with injected VAD failures.

Compiles the production realtime session and the CLI's actual bounded VAD
blocks. Detector results, ASR callbacks and the socket sink are the injected
boundaries; no model, microphone, listener or hosted job is needed. Set
CRISPASR_TEST_REF to a Git revision to run the same runtime probes on old code.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_session_utf8 import definition

ROOT = Path(__file__).resolve().parents[1]


def source(path):
    ref = os.environ.get('CRISPASR_TEST_REF')
    if ref:
        return subprocess.check_output(['git', 'show', f'{ref}:{path}'], cwd=ROOT, text=True)
    return (ROOT / path).read_text()


SUPPORT = r'''
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "crispasr.h"
#include "crispasr_vad.h"
#include "crispasr_turn_names.h"
#include "core/crispasr_env.h"
#include "core/realtime_turn_buffer.h"
#include "crispasr_strict.h"
#include "json.hpp"
using socket_t = int;
static bool fail_full = false, speech = true, fail_turn_open = false, fail_turn_push = false;
static int incremental_mode = 0; // 0: unsupported, 1: success, 2: runtime failure
static int full_calls = 0, incremental_calls = 0, asr_calls = 0, asr_samples = 0, flush_calls = 0;
static int destroyed = 0;
static std::vector<nlohmann::json> events;
static std::string resolved = "fixture-euphon.gguf";
whisper_full_params whisper_full_default_params(enum whisper_sampling_strategy) { return {}; }
static bool ws_send_text(socket_t, const std::string& text) {
    events.push_back(nlohmann::json::parse(text)); return true;
}
std::string crispasr_resolve_vad_model(const whisper_params&) { return resolved; }
bool crispasr_vad_model_is_euphon(const std::string& path) { return path.find("euphon") != std::string::npos; }
struct crispasr_stream_vad {};
crispasr_stream_vad* crispasr_stream_vad_new() { return new crispasr_stream_vad; }
void crispasr_stream_vad_free(crispasr_stream_vad* p) { delete p; }
static std::vector<crispasr_audio_slice> result_slices(int n) {
    return speech ? std::vector<crispasr_audio_slice>{{0, n, 0, n / 160}} : std::vector<crispasr_audio_slice>{};
}
std::vector<crispasr_audio_slice> crispasr_compute_vad_slices(
    const float*, int n, int, const char*, const crispasr_vad_options&, bool* failed) {
    ++full_calls;
    if (failed) *failed = fail_full;
    return fail_full ? std::vector<crispasr_audio_slice>{} : result_slices(n);
}
bool crispasr_stream_vad_slices(crispasr_stream_vad*, const float*, int n, int64_t, int64_t, int,
    const char*, const crispasr_vad_options&, std::vector<crispasr_audio_slice>& out, bool* failed) {
    ++incremental_calls;
    if (failed) *failed = incremental_mode == 2;
    out = incremental_mode == 1 ? result_slices(n) : std::vector<crispasr_audio_slice>{};
    return incremental_mode == 1;
}
bool crispasr_stream_vad_slices(crispasr_stream_vad* s, const float* p, int n, int64_t start, int64_t from,
    int rate, const char* model, const crispasr_vad_options& opts, std::vector<crispasr_audio_slice>& out) {
    return crispasr_stream_vad_slices(s, p, n, start, from, rate, model, opts, out, nullptr);
}
struct crispasr_turns {};
crispasr_turns* crispasr_turns_open(const char*, int) { return fail_turn_open ? nullptr : new crispasr_turns; }
void crispasr_turns_free(crispasr_turns* p) { delete p; }
int crispasr_turns_push(crispasr_turns*, const float*, const float*, int) { return fail_turn_push ? -2 : 0; }
int crispasr_turns_next(crispasr_turns*, crispasr_turn_event*) { return 0; }
int crispasr_turns_turn_open(const crispasr_turns*) { return speech; }
int crispasr_turns_set_option(crispasr_turns*, const char*, double) { return 0; }
struct FakeRealtime : CrispasrRealtimeSession {
    ~FakeRealtime() override { ++destroyed; }
    bool append(const float*, int n, bool flush, callback cb) override {
        if (flush) ++flush_calls;
        else { ++asr_calls; asr_samples += n; }
        cb("fixture transcript", flush); return true;
    }
    void reset() override {}
};
struct FakeBackend : CrispasrBackend {
    const char* name() const override { return "fixture"; }
    uint32_t capabilities() const override { return 0; }
    bool init(const whisper_params&) override { return true; }
    void shutdown() override {}
    std::vector<crispasr_segment> transcribe(const float*, int n, int64_t, const whisper_params&) override {
        ++asr_calls; asr_samples += n; return {};
    }
    std::unique_ptr<CrispasrRealtimeSession> create_realtime_session(const whisper_params&) override {
        return std::unique_ptr<CrispasrRealtimeSession>(new FakeRealtime);
    }
};
static int count_event(const char* type) {
    return (int)std::count_if(events.begin(), events.end(), [&](const nlohmann::json& j) {
        return j.value("type", "") == type;
    });
}
static void require(bool value, const char* message) {
    if (!value) { fprintf(stderr, "%s\n", message); std::exit(1); }
}
'''

CASES = r'''
int main(int argc, char** argv) {
    require(argc == 2, "case required");
    std::string which = argv[1];
    FakeBackend backend;
    std::mutex mutex;
    whisper_params p;
    p.vad = true;
    p.vad_model = "fixture-euphon.gguf";
    p.require_vad = which.find("permissive") == std::string::npos;
    if (which == "pipeline_failure") { p.require_vad = false; p.strict_pipeline = true; }
    if (which == "unresolved") p.vad_model.clear();
    std::vector<float> pcm(1600, 0.25f);
    if (which == "resolve") {
#ifdef HAVE_REALTIME_PREPARE
        whisper_params out;
        resolved.clear();
        require(!crispasr_prepare_realtime_vad(p, out), "strict unresolved VAD accepted");
        p.require_vad = false;
        require(crispasr_prepare_realtime_vad(p, out), "permissive unresolved VAD rejected");
        p.strict_pipeline = true;
        require(!crispasr_prepare_realtime_vad(p, out), "strict-pipeline unresolved VAD accepted");
        resolved = "fixture-euphon.gguf";
        require(crispasr_prepare_realtime_vad(p, out), "resolved VAD rejected");
        require(out.vad_model == resolved, "resolved VAD path not retained");
        return 0;
#else
        require(false, "baseline server starts after unresolved required VAD; no startup guard");
#endif
    }
#ifdef HAVE_CLI_STARTUP
    if (which == "cli_startup") {
        std::string path = resolved;
        fail_full = true;
        require(probe_cli_startup(p, path) == CRISPASR_STRICT_RC_VAD, "unusable required VAD accepted");
        p.require_vad = false;
        require(probe_cli_startup(p, path) == 0 && path.empty(), "permissive startup lost no-VAD fallback");
        require(full_calls == 2, "unusable startup path was not probed in both modes");
        fail_full = speech = false;
        path = resolved;
        require(probe_cli_startup(p, path) == 0 && path == resolved, "startup treated silence as a failure");
        path = "webrtc";
        require(probe_cli_startup(p, path) == 0 && full_calls == 3, "WebRTC startup was unnecessarily probed");
        return 0;
    }
#endif
    if (which == "cli_tail" || which == "cli_full" || which == "cli_incremental" ||
        which == "cli_unsupported" || which == "cli_permissive") {
        fail_full = which != "cli_incremental" && which != "cli_unsupported";
        incremental_mode = which == "cli_incremental" ? 2 : 0;
        const bool required = which != "cli_permissive";
        bool failed = probe_cli_vad(which == "cli_tail", required);
        require(failed == (required && which != "cli_unsupported"), "CLI failure/success mismatch");
        if (which == "cli_incremental") require(full_calls == 0, "strict CLI retried failed incremental VAD");
        if (which == "cli_unsupported") require(full_calls == 1, "CLI dropped unsupported incremental fallback");
        return 0;
    }
    rt_session s(1, &backend, &mutex, p);
    if (which == "unresolved") {
        require(count_event("error") == 1, "unresolved required VAD accepted by session");
    } else if (which == "speech" || which == "silence" || which == "incremental_success" || which == "partial_success" || which == "quiet_commit") {
        speech = which != "silence";
        incremental_mode = which == "incremental_success" ? 1 : 0;
        s.append_audio(pcm, {});
        if (which == "partial_success" || which == "quiet_commit") {
            if (which == "quiet_commit") speech = false;
            s.append_audio(std::vector<float>(700, .25f), {});
            require(asr_samples == 1600, "strict mode fed sub-100ms unchecked samples");
            s.client_commit();
            require(asr_samples == 2300, "strict commit lost or duplicated pending samples");
            require(count_event("conversation.item.input_audio_transcription.completed") == 1,
                    "forced VAD check duplicated the completed event");
        } else {
            require(asr_samples == (speech ? 1600 : 0), "successful speech/silence dispatch changed");
        }
        require(count_event("error") == 0, "healthy VAD reported as failure");
        if (which == "incremental_success") require(full_calls == 0, "healthy incremental VAD rescanned");
        else require(full_calls > 0, "unsupported incremental detector did not use full scan");
        return 0;
    } else if (which == "semantic_failure" || which == "semantic_permissive" || which == "semantic_load") {
        fail_turn_open = which == "semantic_load";
        s.set_turn_detection({{"type", "semantic_vad"}});
        fail_turn_push = true;
        s.append_audio(std::vector<float>(4000, .25f), {});
        if (which == "semantic_permissive") {
            require(asr_samples == 4000, "permissive semantic fallback lost audio");
            require(count_event("error") == 0, "permissive semantic fallback became strict");
            return 0;
        }
        require(asr_samples == 0, "failed semantic VAD forwarded audio to ASR");
        require(count_event("error") == 1, "semantic VAD did not emit error");
        if (which == "semantic_load")
            require(count_event("session.updated") == 0, "failed semantic load acknowledged success");
    } else if (which == "mode_change_failure") {
        fail_full = true;
        s.append_audio(std::vector<float>(80, .25f), {});
        s.set_turn_detection({{"type", "semantic_vad"}});
        require(asr_samples == 0, "mode change forwarded unchecked audio");
        require(count_event("error") == 1, "mode change skipped pending audio validation");
        require(count_event("session.updated") == 0, "failed mode change reported success");
    } else if (which == "active_failure" || which == "small_commit_failure") {
        s.append_audio(pcm, {});
        require(asr_samples == 1600, "fixture did not open an active speech turn");
        fail_full = true;
        s.append_audio(std::vector<float>(700, .25f), {});
        require(asr_samples == 1600, "active strict VAD forwarded unchecked audio before detection");
        if (which == "small_commit_failure") s.client_commit();
        else s.append_audio(std::vector<float>(900, .25f), {});
        require(asr_samples == 1600, "failed active VAD forwarded audio to ASR");
        require(count_event("error") == 1, "active VAD failure was not terminal");
    } else if (which == "incremental_failure") {
        incremental_mode = 2;
        s.append_audio(pcm, {});
        require(full_calls == 0, "failed incremental VAD was retried in strict mode");
        require(asr_samples == 0, "incremental failure fed ASR");
        require(count_event("error") == 1, "incremental failure not reported");
    } else if (which == "permissive") {
        fail_full = true;
        s.append_audio(pcm, {});
        s.append_audio(pcm, {});
        s.client_commit();
        require(asr_samples == 3200, "permissive failure no longer falls back");
        require(count_event("error") == 0, "permissive failure unexpectedly became terminal");
        require(count_event("conversation.item.input_audio_transcription.completed") == 1,
                "permissive commit no longer acknowledged");
        return 0;
    } else { // required initial load or runtime failure, both strict flags
        fail_full = true;
        s.append_audio(pcm, {});
        require(asr_samples == 0, "failed required VAD forwarded audio to ASR");
        require(count_event("error") == 1, "failed required VAD did not emit error");
    }
    const int before_asr = asr_calls, before_samples = asr_samples;
    const size_t before_events = events.size();
    s.append_audio(pcm, {});
    s.client_commit();
    s.set_turn_detection({{"type", "server_vad"}});
    require(asr_calls == before_asr && asr_samples == before_samples, "failed session accepted later audio");
    require(events.size() == before_events, "failed session emitted stale success/update events");
    require(flush_calls == 0, "failed VAD turn flushed ASR");
    require(s.turn.empty() && s.vad_window.empty(), "failed VAD retained pending audio");
    require(!s.realtime, "failed VAD retained native ASR state");
    require(count_event("conversation.item.input_audio_transcription.completed") == 0,
            "failed VAD acknowledged successful transcription");
    return 0;
}
'''


class StreamVadFailureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='issue815-stream-')
        path = Path(cls.tmp.name)
        rt = source('examples/server/realtime_server.cpp')
        run = source('examples/cli/crispasr_run.cpp')
        server = source('examples/cli/crispasr_server.cpp')
        code = SUPPORT + '\n' + definition(rt, 'struct rt_session {') + ';\n'
        marker = 'static bool crispasr_prepare_realtime_vad('
        cls.has_prepare = marker in server
        if cls.has_prepare:
            code += '#define HAVE_REALTIME_PREPARE\n' + definition(server, marker) + '\n'
        startup_marker = 'if (stream_vad_path.empty() ? params.vad || !params.vad_model.empty()'
        report_marker = 'auto report_stream_vad_failure = [&]()'
        cls.has_cli_startup = startup_marker in run and report_marker in run
        if cls.has_cli_startup:
            code += definition(run, 'enum crispasr_strict_rc {') + ';\n'
            code += r'''
#define HAVE_CLI_STARTUP
static int probe_cli_startup(const whisper_params& params, std::string& stream_vad_path) {
    constexpr int SR = 16000;
    const crispasr_vad_options stream_vad_opts;
    const bool require_stream_vad = crispasr_compute_strict_reqs(params).vad;
    std::unique_ptr<int> live_tr;
    const bool stream_json_events = true;
'''
            code += definition(run, report_marker) + ';\n'
            code += definition(run, startup_marker) + '\nreturn 0;\n}\n'
        # Compile the actual caller blocks inside a one-step driver. The only
        # surrounding substitutes are stream state and detector/ASR boundaries.
        tail_marker = 'if (rt_session && !stream_vad_path.empty() && (live_tr || require_stream_vad))'
        if tail_marker in run:
            tail = definition(run, tail_marker)
        else:
            start = run.index('// Where did speech last end? VAD over the newest 3 s.')
            tail = definition(run[start:], 'if (!stream_vad_path.empty())')
        full_start = run.index('                std::vector<crispasr_audio_slice> slices;', run.index('// Monitor: show progress during processing'))
        full_end = run.index('                timing_vad_ms =', full_start)
        full = run[full_start:full_end]
        code += r'''
static bool probe_cli_vad(bool tail, bool require_stream_vad) {
    constexpr int SR = 16000;
    bool rt_session = true, live_tr = true, stream_vad_failed = false;
    const std::string stream_vad_path = "fixture-euphon.gguf";
    const std::vector<float> pcm_window(1600, .25f);
    int64_t cumulative_samples = 1600, rt_last_speech_sample = 0;
    const int vad_off = 0;
    crispasr_vad_options stream_vad_opts;
    std::unique_ptr<crispasr_stream_vad, void(*)(crispasr_stream_vad*)> stream_vad(
        crispasr_stream_vad_new(), crispasr_stream_vad_free);
    do {
        if (tail) {
'''
        code += tail + '\n} else {\n' + full + '\n}\n} while (false);\nreturn stream_vad_failed;\n}\n'
        code += CASES
        (path / 'probe.cpp').write_text(code)
        cls.binary = path / 'probe'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O1', '-pthread',
                        '-fsanitize=undefined', '-fno-sanitize-recover=all',
                        '-I' + str(ROOT / 'include'), '-I' + str(ROOT / 'src'),
                        '-I' + str(ROOT / 'examples'), '-I' + str(ROOT / 'examples/cli'),
                        '-I' + os.environ.get('CRISPASR_GGML_INCLUDE', str(ROOT / 'ggml/include')), str(path / 'probe.cpp'),
                        '-o', str(cls.binary)], check=True, timeout=120)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check_case(self, case):
        run = subprocess.run([str(self.binary), case], text=True, capture_output=True, timeout=15)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        return run

    def test_strict_server_resolution(self):
        if not self.has_prepare:
            self.skipTest('baseline has no separately callable startup resolver')
        self.check_case('resolve')
    def test_strict_session_rejects_unresolved_vad(self): self.check_case('unresolved')
    def test_required_server_vad_failure_is_terminal(self): self.check_case('initial_failure')
    def test_strict_pipeline_server_vad_failure_is_terminal(self): self.check_case('pipeline_failure')
    def test_active_turn_checks_vad_before_asr(self): self.check_case('active_failure')
    def test_commit_checks_pending_short_append(self): self.check_case('small_commit_failure')
    def test_mode_change_checks_pending_short_append(self): self.check_case('mode_change_failure')
    def test_forced_silence_check_commits_only_once(self): self.check_case('quiet_commit')
    def test_semantic_runtime_failure_is_terminal(self): self.check_case('semantic_failure')
    def test_semantic_loader_failure_is_terminal(self): self.check_case('semantic_load')
    def test_incremental_failure_is_not_retried(self): self.check_case('incremental_failure')
    def test_permissive_server_fallback_remains(self): self.check_case('permissive')
    def test_permissive_semantic_fallback_remains(self): self.check_case('semantic_permissive')
    def test_successful_speech_full_scan_fallback(self): self.check_case('speech')
    def test_successful_silence(self): self.check_case('silence')
    def test_successful_incremental_detection(self): self.check_case('incremental_success')
    def test_successful_short_commit_does_not_drop_audio(self): self.check_case('partial_success')
    def test_cli_native_session_failure(self): self.check_case('cli_tail')
    def test_cli_full_scan_failure(self): self.check_case('cli_full')
    def test_cli_incremental_failure(self): self.check_case('cli_incremental')
    def test_cli_unsupported_incremental_fallback(self): self.check_case('cli_unsupported')
    def test_cli_permissive_fallback_remains(self): self.check_case('cli_permissive')
    def test_cli_startup_keeps_permissive_fallback_and_valid_silence(self):
        if not self.has_cli_startup:
            self.skipTest('baseline has no startup probe for unusable streaming VAD')
        event = json.loads(self.check_case('cli_startup').stdout)
        self.assertEqual((event['type'], event['stage']), ('error', 'vad'))


if __name__ == '__main__':
    unittest.main()
