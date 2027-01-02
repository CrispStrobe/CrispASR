"""Model-free checks for TinyASR subtitle and live trace validation."""
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/validation/tinyasr'))
from compare_live_trace import compare
from surfaces import (check_cli, check_cli_words, check_http_stream, check_subtitles, request,
                      reserve_trace, session_word_timings)


class SubtitleChecks(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'speech'
        self.segments = [
            {'text': 'नमस्ते!', 'offsets': {'from': 120, 'to': 950},
             'words': [{'text': 'नमस्ते!', 't0': 12, 't1': 95, 'offsets': {'from': 120, 'to': 950}}]},
            {'text': '', 'offsets': {'from': 950, 'to': 960}},
            {'text': 'ایک\nدو', 'offsets': {'from': 3723040, 'to': 3725010}, 'words': [
                {'text': 'ایک', 't0': 372304, 't1': 372401, 'offsets': {'from': 3723040, 'to': 3724010}},
                {'text': 'دو', 't0': 372401, 't1': 372501, 'offsets': {'from': 3724010, 'to': 3725010}},
            ]},
        ]
        self.words = [('नमस्ते!', 12, 95), ('ایک', 372304, 372401), ('دو', 372401, 372501)]
        self.srt = '1\n00:00:00,120 --> 00:00:00,950\nनमस्ते!\n\n2\n01:02:03,040 --> 01:02:05,010\nایک\nدو\n\n'
        self.vtt = 'WEBVTT\n\n00:00:00.120 --> 00:00:00.950\nनमस्ते!\n\n01:02:03.040 --> 01:02:05.010\nایک\nدو\n\n'
        self.path.with_suffix('.srt').write_text(self.srt, encoding='utf-8')
        self.path.with_suffix('.vtt').write_text(self.vtt, encoding='utf-8')

    def test_exact_unicode_and_timing(self):
        self.assertEqual(check_subtitles(self.path, self.segments), 2)

    def test_missing_export_cannot_reuse_old_file(self):
        def export(args, **kwargs):
            self.assertTrue({'-osrt', '-ovtt', '-ojf'}.issubset(args))
            self.assertEqual(args[args.index('-bs') + 1], '4')
            fresh = args[args.index('-of') + 1]
            data = json.dumps({'transcription': self.segments, 'complete': write_vtt})
            fresh.with_suffix('.json').write_text(data, encoding='utf-8')
            fresh.with_suffix('.srt').write_text(self.srt, encoding='utf-8')
            if write_vtt:
                fresh.with_suffix('.vtt').write_text(self.vtt, encoding='utf-8')

        args = ('cli', 'model', self.path.with_suffix('.wav'), 'hi', 'नमस्ते!  ایک\nدو', self.words)
        with patch('surfaces.subprocess.run', side_effect=export):
            write_vtt = True
            self.assertEqual(check_cli(*args), 2)
            write_vtt = False
            with self.assertRaisesRegex(FileNotFoundError, 'tinyasr-cli-out.vtt'):
                check_cli(*args)
            retained = self.path.parent / 'tinyasr-cli-out.json'
            self.assertTrue(json.loads(retained.read_text(encoding='utf-8'))['complete'])

    def test_word_timings_match_across_segment_boundaries(self):
        words = [SimpleNamespace(text=t, start=a / 100, end=b / 100) for t, a, b in self.words]
        expected = session_word_timings([SimpleNamespace(words=words)])
        self.assertEqual(expected, self.words)
        check_cli_words(self.segments, expected)
        words[0].end = None
        with self.assertRaisesRegex(ValueError, 'Session word lacks timing'):
            session_word_timings([SimpleNamespace(words=words)])

    def test_word_timing_or_text_drift_is_rejected(self):
        word = self.segments[0]['words'][0]
        for key, value, error in [
            ('text', 'नमस्ते', 'differs from Session'),
            ('t0', 13, 'differs from Session'),
            ('t0', 12.0, 'Invalid CLI word 1 times'),
            ('offsets', {'from': 12, 'to': 95}, 'millisecond offsets'),
        ]:
            with self.subTest(key=key, value=value):
                original = word[key]
                word[key] = value
                with self.assertRaisesRegex(ValueError, error):
                    check_cli_words(self.segments, self.words)
                word[key] = original
        self.segments[0]['words'].clear()
        with self.assertRaisesRegex(ValueError, 'CLI has 2 timed words; Session has 3'):
            check_cli_words(self.segments, self.words)

    def test_http_uses_the_same_beam(self):
        with patch('surfaces.urllib.request.urlopen') as send:
            for streaming in (False, True):
                request('http://127.0.0.1:8080', b'wav', 'hi', streaming=streaming)
                body = send.call_args.args[0].data
                self.assertIn(b'name="beam_size"\r\n\r\n4\r\n', body)

    def test_http_live_mismatch_keeps_reconstructed_evidence(self):
        class Response(list):
            headers = SimpleNamespace(get_content_type=lambda: 'text/event-stream')

        response = Response([b'data: {"text":"See"}',
                             b'data: {"text":"Ask what", "replace":true}', b'data: [DONE]'])
        evidence = self.path.with_suffix('.json')
        trace = self.path.with_suffix('.trace.json')
        self.assertEqual(check_http_stream(response, 'Ask what', 17, evidence, trace), 2)
        self.assertFalse(evidence.exists())
        self.assertEqual(json.loads(trace.read_text(encoding='utf-8'))['http']['text'], 'Ask what')
        trace = reserve_trace(self.path.parent)
        with self.assertRaisesRegex(ValueError, 'differs from Session'):
            check_http_stream(response, 'What', 17, evidence, trace)
        with self.assertRaises(FileExistsError):
            reserve_trace(self.path.parent)
        captured = json.loads(evidence.read_text(encoding='utf-8'))
        self.assertEqual(json.loads(trace.read_text(encoding='utf-8')), captured)
        self.assertEqual(captured['session'], {'text': 'What', 'partials': 17})
        self.assertEqual(captured['http']['text'], 'Ask what')
        self.assertTrue(captured['http']['events'][1]['replace'])
        self.assertEqual(captured['http']['done'], 1)

    def test_trace_directory_preserves_first_pair_and_partial_capture(self):
        directory = self.path.parent
        target = reserve_trace(directory)
        with self.assertRaises(FileExistsError):
            reserve_trace(directory)
        self.assertEqual(json.loads(target.read_text(encoding='utf-8')), {'status': 'incomplete'})
        target.unlink()
        for filename in ('session-17-1.f32', 'http-26-1.json'):
            with self.subTest(filename=filename):
                prior = directory / filename
                prior.write_bytes(b'partial')
                with self.assertRaises(FileExistsError):
                    reserve_trace(directory)
                self.assertEqual(prior.read_bytes(), b'partial')
                self.assertFalse(target.exists())
                prior.unlink()

    def test_final_difference_is_independent_of_commit_cadence(self):
        directory = self.path.parent
        start = {'type': 'commit', 'words': [{'text': 'Go.'}]}
        end = {'type': 'commit', 'words': [{'text': 'Ask', 'start': 8.32}, {'text': 'what'}]}

        def write(surface, pushes, finish, final):
            config = {'surface': surface, 'sample_format': 'native-f32'}
            calls = [
                {'kind': 'push', 'offset': 0, 'samples': 2, 'begin_us': 0, 'end_us': 1,
                 'context': None, 'raw_events': json.dumps(pushes)},
                {'kind': 'finish', 'offset': 2, 'samples': 0, 'begin_us': 2, 'end_us': 3,
                 'context': None, 'raw_events': json.dumps(finish)},
            ]
            path = directory / f'{surface}-1-1.json'
            path.write_text(json.dumps({'config': config, 'calls': calls}), encoding='utf-8')
            path.with_suffix('.f32').write_bytes(struct.pack('=ff', 0., 0.125))
            surfaces[surface] = {'text': final}
            (directory / 'surfaces.json').write_text(json.dumps(surfaces), encoding='utf-8')

        surfaces = {}
        write('http', [start, end], [], 'Go. Ask what')
        write('session', [], [start, end], 'Go. Ask what')
        result = compare(directory)
        self.assertEqual(result['first_provider_committed_text_difference'], 0)
        self.assertIsNone(result['first_provider_final_difference'])
        self.assertIsNone(result['first_surface_final_difference'])

        write('session', [], [start, end], 'Go. What')
        result = compare(directory)
        self.assertIsNone(result['first_provider_final_difference'])
        self.assertEqual(result['first_surface_provider_difference'], {'session': 4, 'http': None})
        self.assertEqual(result['first_surface_final_difference'], 4)

        write('session', [], [start, {'type': 'commit', 'words': [{'text': 'What'}]}], 'Go. What')
        result = compare(directory)
        self.assertEqual(result['first_surface_final_difference'], 4)
        diff = result['first_provider_final_difference']
        self.assertEqual(diff['character'], 4)
        self.assertEqual(diff['session']['call'], 1)
        self.assertEqual(diff['session']['event'], 1)
        self.assertEqual(diff['session']['word']['text'], 'What')
        self.assertEqual(diff['http']['call'], 0)
        self.assertEqual(diff['http']['word'], {'text': 'Ask', 'start': 8.32})

        write('session', [start], [], 'Go.')
        self.assertIsNone(compare(directory)['first_provider_final_difference']['session'])
        (directory / 'surfaces.json').write_text('{"status":"incomplete"}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'lacks completed'):
            compare(directory)

    def test_trace_distinguishes_provider_and_surface_differences(self):
        folder = self.path.parent
        trace = folder / 'surfaces.json'
        trace.write_text(json.dumps({'session': {'text': 'Test!'}, 'http': {'text': 'Different'}}),
                         encoding='utf-8')
        for surface, final in [('session', 'Test'), ('http', 'Check')]:
            config = {'surface': surface, 'sample_format': 'native-f32', 'beam': 4}
            calls = [
                {'kind': 'push', 'offset': 0, 'samples': 2, 'begin_us': 10, 'end_us': 20, 'context': None,
                 'raw_events': '[{"type":"commit","words":[{"text":"Temporary"}]}]'},
                {'kind': 'finish', 'offset': 2, 'samples': 0, 'begin_us': 30, 'end_us': 40, 'context': None,
                 'raw_events': json.dumps([{'type': 'replace', 'words': [
                     {'text': final}, {'text': '!', 'join': True}]}])},
            ]
            (folder / f'{surface}-1-1.json').write_text(json.dumps({'config': config, 'calls': calls}),
                                                        encoding='utf-8')
            (folder / f'{surface}-1-1.f32').write_bytes(struct.pack('=ff', 0., 0.125))
        observed = compare(folder)
        self.assertTrue(observed['config_equal'])
        self.assertIsNone(observed['first_pcm_difference_sample'])
        self.assertIsNone(observed['first_call_shape_difference'])
        self.assertEqual(observed['first_provider_events_difference'], 1)
        self.assertEqual(observed['first_provider_committed_text_difference'], 1)
        self.assertEqual(observed['provider_final'], {'session': 'Test!', 'http': 'Check!'})
        diff = observed['first_provider_final_difference']
        self.assertEqual(diff['session']['type'], 'replace')
        self.assertEqual(diff['session']['word']['text'], 'Test')
        self.assertEqual(diff['http']['word']['text'], 'Check')
        self.assertEqual(observed['first_surface_provider_difference'], {'session': None, 'http': 0})
        self.assertEqual(observed['surface_matches_provider'], {'session': True, 'http': False})
        (folder / 'http-1-1.f32').write_bytes(struct.pack('=ff', 0., 0.250))
        self.assertEqual(compare(folder)['first_pcm_difference_sample'], 1)
        (folder / 'http-1-1.f32').write_bytes(struct.pack('=f', 0.))
        with self.assertRaisesRegex(ValueError, 'PCM length'):
            compare(folder)

    def test_bad_json_offsets(self):
        for start, end in [(-10, 950), (120, 110), (121, 950)]:
            with self.subTest(start=start, end=end):
                self.segments[0]['offsets'] = {'from': start, 'to': end}
                with self.assertRaisesRegex(ValueError, 'Invalid CLI offsets'):
                    check_subtitles(self.path, self.segments)

    def test_text_or_time_changed(self):
        for ext, original in [('.srt', self.srt), ('.vtt', self.vtt)]:
            for old, new in [('नमस्ते!', 'नमस्ते'), ('120', '130'), ('010', '020')]:
                with self.subTest(ext=ext, old=old):
                    self.path.with_suffix(ext).write_text(original.replace(old, new), encoding='utf-8')
                    with self.assertRaisesRegex(ValueError, ext[1:]):
                        check_subtitles(self.path, self.segments)
            self.path.with_suffix(ext).write_text(original, encoding='utf-8')

    def test_malformed_exports(self):
        for ext, bad in [('.srt', self.srt.replace('2\n01:', '1\n01:')),
                         ('.srt', self.srt.replace(',', '.')),
                         ('.vtt', self.vtt.replace('WEBVTT\n\n', '')),
                         ('.vtt', self.vtt.split('01:02:')[0]),
                         ('.vtt', self.vtt + 'unexpected\n\n')]:
            with self.subTest(ext=ext, bad=bad):
                path = self.path.with_suffix(ext)
                path.write_text(bad, encoding='utf-8')
                with self.assertRaisesRegex(ValueError, ext[1:]):
                    check_subtitles(self.path, self.segments)
                path.write_text(self.srt if ext == '.srt' else self.vtt, encoding='utf-8')


if __name__ == '__main__':
    unittest.main()
