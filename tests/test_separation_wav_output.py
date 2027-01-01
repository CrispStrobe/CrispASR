"""Exercise the production stem writer on real files and with real decoders.

The small C++ fixture compiles the unchanged write_stems function body from
the CLI with its real serialization headers. It replaces only whisper_params
and backend-produced sample buffers; no separation model is loaded.

Run the classes separately for filesystem controls or FFmpeg integration:
    python tests/test_separation_wav_output.py StemFilesystemTests -v
    CRISPASR_REQUIRE_FFMPEG=1 python tests/test_separation_wav_output.py StemDecoderTests -v

CRISPASR_TEST_SOURCE_ROOT selects another checkout for baseline comparisons.
CRISPASR_WAV_TEST_CXXFLAGS adds compiler flags, for example sanitizer flags.
"""

import json
import math
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import tempfile
import unittest


ROOT = Path(os.environ.get("CRISPASR_TEST_SOURCE_ROOT", Path(__file__).resolve().parents[1]))
FORMATS = {"pcm16": (1, 16, "pcm_s16le"), "pcm24": (1, 24, "pcm_s24le"), "f32": (3, 32, "pcm_f32le")}
DIAGNOSTIC = (0.0, 0.5, -0.5, 1.0, -1.0, 0.12345, -0.75, 1.25, -1.25, 0.375, -0.0625, 0.875)


def as_f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def round_away_from_zero(value):
    return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)


def expected_samples(frames, channels, sample_format):
    """Independent expected decoded values for the first diagnostic stem."""
    result = []
    for index in range(frames * channels):
        value = as_f32(DIAGNOSTIC[(index * 5) % len(DIAGNOSTIC)])
        if sample_format == "pcm16":
            value = max(-1.0, min(1.0, value))
            value = round_away_from_zero(as_f32(value * 32767.0)) / 32768.0
        elif sample_format == "pcm24":
            value = max(-1.0, min(1.0, value))
            value = round_away_from_zero(value * 8388607.0) / 8388608.0
        result.append(value)
    return result


def writer_fixture():
    source = (ROOT / "examples/cli/crispasr_separate_cli.cpp").read_text(encoding="utf-8")
    start = source.index("int write_stems(const crispasr_separation_view&")
    end = source.index("\n}\n\n} // namespace", start) + 2
    production_writer = source[start:end]
    return r'''
#include "core/separation_io.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

struct whisper_params {
    std::string wav_format;
    std::string stems;
    std::string sep_output_dir;
    bool no_prints = false;
};
''' + production_writer + r'''

int main(int argc, char** argv) {
    if (argc != 8) return 2;
    const int frames = std::stoi(argv[3]);
    const int channels = std::stoi(argv[4]);
    const int rate = std::stoi(argv[5]);
    const std::string scenario = argv[6];
    const float diagnostic[] = {0.0f, 0.5f, -0.5f, 1.0f, -1.0f, 0.12345f,
                                -0.75f, 1.25f, -1.25f, 0.375f, -0.0625f, 0.875f};
    const size_t count = frames > 0 && channels > 0
                             ? static_cast<size_t>(frames) * channels : 1;
    std::vector<float> first(count), second(count);
    for (size_t i = 0; i < count; ++i) {
        first[i] = diagnostic[(i * 5) % 12];
        second[i] = diagnostic[(i * 5 + 3) % 12];
    }
    const float* sources[] = {first.data(), second.data()};
    const char* names[] = {"Vocals", "Drums"};
    if (scenario == "null-first") sources[0] = nullptr;
    if (scenario == "null-second") sources[1] = nullptr;
    if (scenario == "null-name") names[0] = nullptr;
    crispasr_separation_view view;
    view.n_sources = 2;
    view.n_channels = channels;
    view.n_frames = frames;
    view.sample_rate = rate;
    view.sources = scenario == "null-array" ? nullptr : sources;
    view.source_names = scenario == "no-names" ? nullptr : names;
    whisper_params params;
    params.wav_format = argv[2];
    params.stems = argv[7];
    params.sep_output_dir = argv[1];
    std::printf("%d\n", write_stems(view, "diagnostic.input.wav", params));
    return 0;
}
'''


class WriterFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        if not compiler or shutil.which(compiler[0]) is None:
            reason = "A C++17 compiler is required for the production writer fixture"
            if os.environ.get("CRISPASR_REQUIRE_FFMPEG") == "1":
                raise RuntimeError(reason)
            raise unittest.SkipTest(reason)
        cls.build_dir = tempfile.TemporaryDirectory(prefix="separation-wav-build-")
        cls.addClassCleanup(cls.build_dir.cleanup)
        cls.binary = Path(cls.build_dir.name) / "stem-writer"
        fixture = Path(cls.build_dir.name) / "stem-writer.cpp"
        fixture.write_text(writer_fixture(), encoding="utf-8")
        flags = shlex.split(os.environ.get("CRISPASR_WAV_TEST_CXXFLAGS", ""))
        subprocess.run(
            compiler + ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror"]
            + flags + ["-I", str(ROOT / "src"), str(fixture), "-o", str(cls.binary)],
            check=True, capture_output=True, text=True, timeout=60,
        )

    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="separation-wav-files-")
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)

    def write_stems(self, sample_format="pcm24", frames=3, channels=1, rate=24000,
                    scenario="valid", selected="vocals", directory=None, create_directory=True):
        directory = directory or self.work / "output"
        if create_directory:
            directory.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            [str(self.binary), str(directory), sample_format, str(frames), str(channels),
             str(rate), scenario, selected],
            capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return int(result.stdout.strip()), result.stderr, directory

    def assert_wave_chunks(self, path, sample_format, frames, channels, rate):
        """Walk chunks using the RIFF size contract, independently of the encoder."""
        data = path.read_bytes()
        tag, bits, _ = FORMATS[sample_format]
        payload_size = frames * channels * (bits // 8)
        self.assertEqual(data[:4], b"RIFF")
        self.assertEqual(data[8:12], b"WAVE")
        self.assertEqual(struct.unpack_from("<I", data, 4)[0], len(data) - 8)
        chunks = {}
        offset = 12
        while offset < len(data):
            self.assertLessEqual(offset + 8, len(data), "truncated RIFF chunk header")
            name, size = struct.unpack_from("<4sI", data, offset)
            self.assertNotIn(name, chunks)
            begin = offset + 8
            end = begin + size
            padded_end = end + (size & 1)
            self.assertLessEqual(padded_end, len(data), "missing RIFF pad byte")
            if size & 1:
                self.assertEqual(data[end:padded_end], b"\0")
            chunks[name] = data[begin:end]
            offset = padded_end
        self.assertEqual(offset, len(data))
        self.assertEqual(set(chunks), {b"fmt ", b"data"})
        self.assertEqual(len(chunks[b"data"]), payload_size)
        self.assertEqual(len(data), 44 + payload_size + (payload_size & 1))
        self.assertEqual(
            struct.unpack("<HHIIHH", chunks[b"fmt "]),
            (tag, channels, rate, rate * channels * (bits // 8), channels * (bits // 8), bits),
        )


class StemFilesystemTests(WriterFixture):
    def test_selected_stems_are_written_and_counted(self):
        for sample_format in FORMATS:
            with self.subTest(format=sample_format):
                count, log, directory = self.write_stems(
                    sample_format, selected=" VOCALS ", directory=self.work / sample_format,
                )
                self.assertEqual(count, 1)
                self.assertEqual(log.count("crispasr: wrote "), 1)
                self.assertEqual({p.name for p in directory.iterdir()}, {"diagnostic.input_vocals.wav"})
                self.assert_wave_chunks(directory / "diagnostic.input_vocals.wav", sample_format, 3, 1, 24000)

    def test_all_stems_are_written_and_counted(self):
        count, log, directory = self.write_stems("f32", selected="all")
        self.assertEqual(count, 2)
        self.assertEqual(log.count("crispasr: wrote "), 2)
        self.assertEqual({p.name for p in directory.iterdir()},
                         {"diagnostic.input_vocals.wav", "diagnostic.input_drums.wav"})

    def test_empty_or_invalid_view_does_not_create_output(self):
        cases = [
            {"frames": 0}, {"frames": -1}, {"channels": 0}, {"channels": -1},
            {"rate": 0}, {"rate": -1}, {"scenario": "null-array"}, {"scenario": "null-first"},
        ]
        for sample_format in FORMATS:
            for index, case in enumerate(cases):
                with self.subTest(format=sample_format, case=case):
                    count, log, directory = self.write_stems(
                        sample_format, directory=self.work / (sample_format + str(index)), **case,
                    )
                    self.assertEqual(count, 0)
                    self.assertNotIn("crispasr: wrote ", log)
                    self.assertEqual(list(directory.iterdir()), [])

    def test_rejected_encoding_preserves_existing_file(self):
        for sample_format in FORMATS:
            with self.subTest(format=sample_format):
                directory = self.work / sample_format
                directory.mkdir()
                output = directory / "diagnostic.input_vocals.wav"
                output.write_bytes(b"existing output must survive rejected encoding\n")
                original = output.read_bytes()
                count, log, _ = self.write_stems(sample_format, frames=0, directory=directory)
                self.assertEqual(output.read_bytes(), original)
                self.assertEqual(count, 0)
                self.assertNotIn("crispasr: wrote ", log)

    def test_only_successfully_encoded_stems_count(self):
        count, log, directory = self.write_stems(scenario="null-first", selected="all")
        self.assertEqual(count, 1)
        self.assertEqual(log.count("crispasr: wrote "), 1)
        self.assertEqual({p.name for p in directory.iterdir()}, {"diagnostic.input_drums.wav"})

    def test_missing_directory_is_not_reported_as_success(self):
        count, log, directory = self.write_stems(create_directory=False)
        self.assertEqual(count, 0)
        self.assertNotIn("crispasr: wrote ", log)
        self.assertFalse(directory.exists())

    @unittest.skipUnless(Path("/dev/full").exists(), "/dev/full is unavailable")
    def test_buffered_write_failure_is_not_reported_as_success(self):
        directory = self.work / "output"
        directory.mkdir()
        output = directory / "diagnostic.input_vocals.wav"
        try:
            output.symlink_to("/dev/full")
        except (OSError, NotImplementedError) as error:
            self.skipTest("symlink creation unavailable: " + str(error))
        count, log, _ = self.write_stems(directory=directory)
        self.assertEqual(count, 0)
        self.assertNotIn("crispasr: wrote ", log)

    def test_missing_name_array_uses_fallback_labels(self):
        count, _, directory = self.write_stems(scenario="no-names", selected="all")
        self.assertEqual(count, 2)
        self.assertEqual({p.name for p in directory.iterdir()},
                         {"diagnostic.input_stem0.wav", "diagnostic.input_stem1.wav"})

    def test_missing_name_entry_uses_fallback_label(self):
        count, _, directory = self.write_stems(scenario="null-name", selected="stem0")
        self.assertEqual(count, 1)
        self.assertTrue((directory / "diagnostic.input_stem0.wav").is_file())

    def test_unknown_selection_writes_nothing(self):
        count, _, directory = self.write_stems(selected="not-a-stem")
        self.assertEqual(count, 0)
        self.assertEqual(list(directory.iterdir()), [])

    def test_invalid_format_writes_nothing(self):
        count, log, directory = self.write_stems("not-a-format")
        self.assertEqual(count, 0)
        self.assertIn("invalid WAV format", log)
        self.assertEqual(list(directory.iterdir()), [])


class StemDecoderTests(WriterFixture):
    @classmethod
    def setUpClass(cls):
        missing = [tool for tool in ("ffprobe", "ffmpeg") if shutil.which(tool) is None]
        if missing:
            reason = "Real decoder tests require " + ", ".join(missing)
            if os.environ.get("CRISPASR_REQUIRE_FFMPEG") == "1":
                raise RuntimeError(reason)
            raise unittest.SkipTest(reason)
        super().setUpClass()

    def test_real_decoder_roundtrips(self):
        completed = 0
        for sample_format, (_, bits, codec) in FORMATS.items():
            for channels in (1, 2):
                for frames in (1, 3, 4, 257, 24001):
                    rate = 24000 if channels == 1 else 44100
                    with self.subTest(format=sample_format, channels=channels, frames=frames):
                        case = "{}-{}ch-{}frames".format(sample_format, channels, frames)
                        count, _, directory = self.write_stems(
                            sample_format, frames, channels, rate, directory=self.work / case,
                        )
                        self.assertEqual(count, 1)
                        path = directory / "diagnostic.input_vocals.wav"
                        self.assert_wave_chunks(path, sample_format, frames, channels, rate)
                        probe = subprocess.run(
                            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                             "stream=codec_name,sample_rate,channels,bits_per_sample,duration_ts,time_base",
                             "-of", "json", str(path)],
                            check=True, capture_output=True, text=True, timeout=20,
                        )
                        streams = json.loads(probe.stdout)["streams"]
                        self.assertEqual(len(streams), 1)
                        stream = streams[0]
                        self.assertEqual(stream["codec_name"], codec)
                        self.assertEqual(int(stream["sample_rate"]), rate)
                        self.assertEqual(stream["channels"], channels)
                        self.assertEqual(stream["bits_per_sample"], bits)
                        self.assertEqual(stream["time_base"], "1/" + str(rate))
                        self.assertEqual(int(stream["duration_ts"]), frames)
                        decode = subprocess.run(
                            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
                             "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"],
                            check=True, capture_output=True, timeout=20,
                        )
                        self.assertEqual(len(decode.stdout), frames * channels * 4)
                        actual = struct.unpack("<{}f".format(frames * channels), decode.stdout)
                        expected = expected_samples(frames, channels, sample_format)
                        self.assertEqual(actual, tuple(expected))
                        completed += 1
        self.assertEqual(completed, 30)
        print("FFmpeg/ffprobe: {} real WAV roundtrips passed".format(completed), flush=True)


if __name__ == "__main__":
    result = unittest.main(exit=False).result
    if not result.wasSuccessful():
        raise SystemExit(1)
    # setUpClass skips execute no cases; expose that to CTest instead of PASS.
    if result.testsRun == 0 and result.skipped:
        raise SystemExit(77)
