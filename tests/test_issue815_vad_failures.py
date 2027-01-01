"""Run the production VAD dispatcher/CLI policy with injected backend failures.

No weights, downloads or hosted runner are needed. The native fixture replaces
only model loading/inference; production dispatch, segment finishing, the long
audio heuristic, CLI fallback and the low-level C ABI all execute unchanged.
CRISPASR_TEST_SOURCE_REF can select an existing Git revision for an A/B check.
"""

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ("euphon", "pair", "firered", "marblenet", "encdec", "webrtc", "silero")


def source(path):
    ref = os.environ.get("CRISPASR_TEST_SOURCE_REF")
    if ref:
        return subprocess.check_output(
            ["git", "show", f"{ref}:{path}"], cwd=ROOT, text=True
        )
    return (ROOT / path).read_text()


def definition(text, marker):
    tail = text[text.index(marker):]
    masked = re.sub(
        r'''//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*' ''',
        lambda match: " " * len(match.group()), tail, flags=re.VERBOSE,
    )
    begin = masked.index("{")
    depth, end = 1, begin + 1
    while depth:
        depth += (masked[end] == "{") - (masked[end] == "}")
        end += 1
    return tail[:end]


class VadFailurePropagation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="issue815-vad-")
        path = Path(cls.temp.name)
        vad = source("src/crispasr_vad.cpp")
        cls.marblenet_probs = "marblenet_vad_probs(vctx," in vad
        fixture = (ROOT / "tests/fixtures/issue815-vad-failures.cpp").read_text()
        helpers = "\n".join(definition(vad, marker) for marker in (
            "static bool is_firered_vad_model(",
            "static bool is_single_euphon(",
            "bool crispasr_vad_split_pair(",
            "bool crispasr_vad_model_is_euphon(",
            "static std::vector<crispasr_audio_slice> slices_from_probs(",
            "static std::vector<crispasr_audio_slice> compute_euphon_vadr_slices(",
            "static std::vector<crispasr_audio_slice> compute_firered_vad_slices(",
            "std::vector<crispasr_audio_slice> crispasr_fixed_chunk_slices(",
            "std::vector<crispasr_audio_slice> crispasr_rechunk_slices(",
        ))
        fixture = fixture.replace("// PRODUCTION_HELPERS", helpers)
        # Rename only the definitions so a transparent wrapper can count calls.
        finish = definition(vad, "static std::vector<crispasr_audio_slice> finish_vad_slices(")
        fixture = fixture.replace("// PRODUCTION_FINISH", finish.replace(
            "finish_vad_slices(", "production_finish_vad_slices(", 1))
        energy = definition(vad, "std::vector<crispasr_audio_slice> crispasr_energy_chunk_slices(")
        fixture = fixture.replace("// PRODUCTION_ENERGY", energy.replace(
            "crispasr_energy_chunk_slices(", "production_energy_chunk_slices(", 1))
        fixture = fixture.replace("// PRODUCTION_DISPATCH", definition(
            vad, "std::vector<crispasr_audio_slice> crispasr_compute_vad_slices("))
        stream_mark = "bool crispasr_stream_vad_slices("
        stream_functions = [definition(vad[match.start():], stream_mark)
                            for match in re.finditer(re.escape(stream_mark), vad)]
        extended_stream = "bool*" in stream_functions[0].split("{", 1)[0]
        fixture = fixture.replace("// STREAM_SIGNATURE", "#define HAVE_STREAM_FAILURE_FLAG " +
                                  str(int(extended_stream)))
        stream = definition(vad, "struct crispasr_stream_vad {") + ";\n"
        stream += "\n".join(definition(vad, marker) for marker in (
            "crispasr_stream_vad* crispasr_stream_vad_new(",
            "void crispasr_stream_vad_free(",
            "static bool is_incremental_vad_path(",
        ))
        fixture = fixture.replace("// PRODUCTION_STREAM", stream + "\n" + "\n".join(stream_functions))
        fixture = fixture.replace("// PRODUCTION_CLI", definition(
            source("examples/cli/crispasr_vad_cli.cpp"),
            "std::vector<crispasr_audio_slice> crispasr_compute_audio_slices("))
        fixture = fixture.replace("// PRODUCTION_ABI", definition(
            source("src/crispasr_c_api.cpp"), "CA_EXPORT int crispasr_vad_slices("
        ).replace("CA_EXPORT ", "", 1))
        (path / "probe.cpp").write_text(fixture)
        cls.binary = path / "probe"
        subprocess.run([
            os.environ.get("CXX", "c++"), "-std=c++17", "-O1",
            "-fsanitize=undefined", "-fno-sanitize-recover=all",
            "-I" + str(ROOT / "src"), str(path / "probe.cpp"), "-o", str(cls.binary),
        ], check=True)
        for name in ("euphon.gguf", "silero.bin", "firered-vad.gguf", "marblenet-vad.gguf",
                     "whisper-vad.gguf"):
            # A readable file is not proof that loading/inference succeeded.
            (path / name).write_bytes(b"not a model\n")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_case(self, mode, backend, fault, seconds=2, variant="readable"):
        env = os.environ.copy()
        env.pop("CRISPASR_VAD_FAILOVER", None)
        env.pop("CRISPASR_SPEECHLESS_GATE", None)
        run = subprocess.run(
            [str(self.binary), mode, backend, fault, str(seconds), variant],
            cwd=self.temp.name, env=env, text=True, capture_output=True, timeout=15,
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        return json.loads(run.stdout)

    def errors(self):
        for backend in BACKENDS:
            for fault in ("load", "detect"):
                if backend == "webrtc" and fault == "load":
                    continue  # WebRTC has no model loader.
                yield backend, fault

    def test_backend_errors_never_reach_long_audio_heuristic(self):
        for backend, fault in self.errors():
            for seconds in (2, 120):
                with self.subTest(backend=backend, fault=fault, seconds=seconds):
                    result = self.run_case("dispatch", backend, fault, seconds)
                    self.assertTrue(result["failed"], result)
                    self.assertEqual(result["slices"], 0, result)
                    self.assertEqual(result["finished"], 0, result)
                    self.assertEqual(result["energy"], 0, result)
                    self.assertEqual(result["detected"], fault == "detect", result)

    def test_errors_remain_empty_without_optional_failure_pointer(self):
        for backend, fault in self.errors():
            with self.subTest(backend=backend, fault=fault):
                result = self.run_case("dispatch", backend, fault, 120, "null-flag")
                self.assertEqual(result["slices"], 0, result)
                self.assertEqual(result["finished"], 0, result)

    def test_public_vad_slices_returns_error_and_no_spans(self):
        for backend, fault in self.errors():
            for seconds in (2, 120):
                with self.subTest(backend=backend, fault=fault, seconds=seconds):
                    result = self.run_case("abi", backend, fault, seconds)
                    self.assertEqual(result["rc"], -3, result)
                    self.assertFalse(result["spans"], result)
                    self.assertEqual(result["finished"], 0, result)

    def test_successful_silence_is_not_an_error(self):
        for backend in BACKENDS:
            for seconds, variant in ((2, "readable"), (120, "zero")):
                with self.subTest(backend=backend, seconds=seconds):
                    result = self.run_case("dispatch", backend, "empty", seconds, variant)
                    self.assertFalse(result["failed"], result)
                    self.assertEqual(result["slices"], 0, result)
                    self.assertEqual(result["finished"], 1, result)
                    self.assertEqual(result["detected"], 1, result)

    def test_long_nonzero_success_still_uses_existing_heuristic(self):
        # This control proves the preceding failure tests really cross the
        # threshold where an unreported backend error used to create chunks.
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                result = self.run_case("dispatch", backend, "empty", 120)
                self.assertFalse(result["failed"], result)
                self.assertEqual(result["slices"], 4, result)
                self.assertEqual(result["finished"], 1, result)
                self.assertEqual((result["start"], result["end"]), (0, 120 * 16000), result)

    def test_successful_speech_preserves_measured_boundaries(self):
        for backend in BACKENDS:
            for seconds in (2, 120):
                with self.subTest(backend=backend, seconds=seconds):
                    result = self.run_case("dispatch", backend, "speech", seconds)
                    self.assertFalse(result["failed"], result)
                    self.assertEqual(result["slices"], 1, result)
                    self.assertEqual((result["start"], result["end"]),
                                     (4000, seconds * 16000 - 4000), result)
                    self.assertEqual(result["finished"], 1, result)

    def test_cli_fallback_uses_status_not_file_readability(self):
        for backend, fault in self.errors():
            for variant in ("readable", "missing"):
                with self.subTest(backend=backend, fault=fault, variant=variant):
                    result = self.run_case("cli", backend, fault, 2, variant)
                    self.assertTrue(result["failed"], result)
                    self.assertEqual(result["slices"], 1, result)
                    self.assertEqual(result["energy"], 1, result)
                    self.assertEqual(result["finished"], 0, result)
                    self.assertEqual((result["start"], result["end"]), (0, 32000), result)

    def test_cli_successful_silence_does_not_fall_back(self):
        for backend in BACKENDS:
            for seconds, variant in ((2, "readable"), (120, "zero")):
                with self.subTest(backend=backend, seconds=seconds):
                    result = self.run_case("cli", backend, "empty", seconds, variant)
                    self.assertFalse(result["failed"], result)
                    self.assertEqual(result["slices"], 0, result)
                    self.assertEqual(result["energy"], 0, result)

    def test_cli_successful_speech_does_not_fall_back(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                result = self.run_case("cli", backend, "speech")
                self.assertFalse(result["failed"], result)
                self.assertEqual(result["slices"], 1, result)
                self.assertEqual(result["energy"], 0, result)
                self.assertEqual((result["start"], result["end"]), (4000, 28000), result)

    def test_resolver_failure_and_unrequested_vad_remain_distinct(self):
        for fault in ("resolve", "not-requested"):
            with self.subTest(fault=fault):
                result = self.run_case("cli", "silero", fault)
                self.assertEqual(result["failed"], fault == "resolve", result)
                self.assertEqual(result["slices"], 1, result)
                self.assertEqual(result["energy"], 1, result)
                self.assertEqual(result["detected"], 0, result)

    def test_probability_segment_failure_is_not_silence(self):
        backends = ("euphon", "pair", "silero", "marblenet") if self.marblenet_probs else ("euphon", "pair", "silero")
        for backend in backends:
            for seconds in (2, 120):
                for mode in ("dispatch", "abi", "cli"):
                    with self.subTest(backend=backend, seconds=seconds, mode=mode):
                        result = self.run_case(mode, backend, "segment", seconds)
                        self.assertEqual(result["finished"], 0, result)
                        if mode == "abi":
                            self.assertEqual(result["rc"], -3, result)
                            self.assertFalse(result["spans"], result)
                        else:
                            self.assertTrue(result["failed"], result)
                            self.assertEqual(result["energy"], mode == "cli", result)
                            if mode == "dispatch":
                                self.assertEqual(result["slices"], 0, result)

    def test_marblenet_no_frames_is_successful_silence(self):
        if not self.marblenet_probs:
            self.skipTest("baseline uses the segment-based MarbleNet API")
        result = self.run_case("dispatch", "marblenet", "no-frames")
        self.assertFalse(result["failed"], result)
        self.assertEqual(result["slices"], 0, result)
        self.assertEqual(result["detected"], 1, result)

    def test_incremental_errors_are_explicit_and_close_failed_state(self):
        for backend in ("euphon", "pair", "silero"):
            for fault in ("load", "detect", "continue", "segment"):
                with self.subTest(backend=backend, fault=fault):
                    result = self.run_case("stream", backend, fault)
                    self.assertFalse(result["rc"], result)
                    self.assertTrue(result["failed"], result)
                    self.assertEqual(result["slices"], 0, result)
                    self.assertEqual(result["finished"], 0, result)
                    self.assertTrue(result["closed"], result)

    def test_unsupported_incremental_backend_can_use_full_scan(self):
        for backend in ("firered", "marblenet", "encdec", "webrtc"):
            with self.subTest(backend=backend):
                result = self.run_case("stream", backend, "speech")
                self.assertFalse(result["rc"], result)
                self.assertFalse(result["failed"], result)
                self.assertEqual(result["detected"], 0, result)
                self.assertEqual(result["finished"], 0, result)
                self.assertEqual(result["slices"], 0, result)
                full_scan = self.run_case("dispatch", backend, "speech")
                self.assertFalse(full_scan["failed"], full_scan)
                self.assertEqual(full_scan["slices"], 1, full_scan)

    def test_successful_incremental_detection_and_legacy_overload(self):
        for backend in ("euphon", "pair", "silero"):
            for fault in ("empty", "speech"):
                for variant in ("readable", "legacy"):
                    with self.subTest(backend=backend, fault=fault, variant=variant):
                        result = self.run_case("stream", backend, fault, variant=variant)
                        self.assertTrue(result["rc"], result)
                        self.assertFalse(result["failed"], result)
                        self.assertEqual(result["slices"], fault == "speech", result)
                        self.assertEqual(result["finished"], 1, result)
                        self.assertFalse(result["closed"], result)


if __name__ == "__main__":
    unittest.main()
