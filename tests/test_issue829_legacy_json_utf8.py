"""Exercise the legacy Whisper -ojf writer without a model or decoder."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_session_utf8 import definition


ROOT = Path(__file__).resolve().parents[1]


class LegacyWhisperJsonUtf8Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.path = Path(directory.name)
        cli_path = 'examples/cli/cli.cpp'
        ref = os.environ.get('CRISPASR_TEST_REF')
        if ref:
            cli = subprocess.check_output(['git', 'show', f'{ref}:{cli_path}'], cwd=ROOT, text=True)
        else:
            cli = (ROOT / cli_path).read_text(encoding='utf-8')
        timestamps = (ROOT / 'examples/common-crispasr.cpp').read_text(encoding='utf-8')
        code = definition(timestamps, 'std::string to_timestamp(') + '\n'
        old_escaper = 'static char* escape_double_quotes_and_backslashes('
        if old_escaper in cli:
            code += definition(cli, old_escaper) + '\n'
        code += definition(cli, 'static void output_json(') + '\n'
        (cls.path / 'legacy_json.inc').write_text(code, encoding='utf-8')

        ggml_include = os.environ.get('CRISPASR_GGML_INCLUDE', str(ROOT / 'ggml/include'))
        cls.binary = cls.path / 'legacy-json'
        subprocess.run([
            os.environ.get('CXX', 'c++'), '-std=c++17',
            '-I', str(cls.path), '-I', str(ROOT / 'include'), '-I', ggml_include,
            '-I', str(ROOT / 'src'), '-I', str(ROOT / 'examples/cli'),
            str(ROOT / 'tests/fixtures/issue829-legacy-json.cpp'),
            str(ROOT / 'examples/cli/crispasr_output.cpp'), '-o', str(cls.binary),
        ], check=True, timeout=60)

    def output(self, case):
        path = self.path / f'{case}.json'
        subprocess.run([self.binary, path, case], check=True, timeout=10)
        return json.loads(path.read_bytes().decode('utf-8'))['transcription']

    def test_reported_split_preserves_text_and_original_token_records(self):
        segment, = self.output('split')
        self.assertEqual(segment['text'], 'あら、串がない')
        tokens = segment['tokens']
        self.assertEqual([token['text'] for token in tokens], ['あら、', '', '串', 'がない'])
        self.assertEqual(''.join(token['text'] for token in tokens), segment['text'])
        self.assertEqual([token['id'] for token in tokens], [901, 940, 110, 902])
        self.assertEqual([token['p'] for token in tokens], [.625, .75, .875, .5])
        self.assertEqual([token['t_dtw'] for token in tokens], [201, 211, 227, 237])
        self.assertEqual([token['offsets'] for token in tokens], [
            {'from': 0, 'to': 90}, {'from': 90, 'to': 170},
            {'from': 170, 'to': 240}, {'from': 240, 'to': 300},
        ])
        self.assertEqual(tokens[2]['timestamps'], {'from': '00:00:00,170', 'to': '00:00:00,240'})

    def test_incomplete_tail_stays_in_its_segment_and_control_bytes_roundtrip(self):
        tail, next_segment = self.output('tail')
        self.assertEqual([token['text'] for token in tail['tokens']], ['tail\ufffd\ufffd'])
        self.assertEqual([token['text'] for token in next_segment['tokens']], ['\ufffd', 'q"\\\n\0'])


if __name__ == '__main__':
    unittest.main()
