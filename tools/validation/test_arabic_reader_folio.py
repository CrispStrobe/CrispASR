"""Fixture-only checks for the hosted Folio CLI trace."""

import copy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import arabic_second_opinion_remote as runner
from arabic_second_opinion_remote import check_folio_readings


class FolioTraceTests(unittest.TestCase):
    def setUp(self):
        self.source = 'علم، علم.'
        self.primary = 'عَلَم'
        self.other = 'عِلْم'
        word = {'text': self.primary, 'marks': 'modelled', 'doubtful': True, 'other': [{'text': self.other}]}
        passage = {'text': 'عَلَم، عَلَم.', 'words': [word, copy.deepcopy(word)]}
        self.baseline = {'language': 'ar', 'passages': [passage]}
        self.reviewed = copy.deepcopy(self.baseline)
        self.words = self.reviewed['passages'][0]['words']
        self.words[1]['second_opinion'] = self.other
        self.helper = {'language': 'ar', 'text': passage['text'], 'words': [
            {'input': [0, 6], 'text': self.primary},
            {'input': [9, 6], 'text': self.primary, 'second_opinion': self.other, 'readings': [self.other]},
        ]}

    def check(self):
        return check_folio_readings(self.source, self.baseline, self.reviewed, self.helper)

    def test_exact_helper_span(self):
        self.assertEqual(self.check(), {
            'native_offers': 1, 'abstained': 0, 'baseline_preserved': True,
            'shown': [{'input': [9, 6], 'opinion': self.other}],
        })

    def test_abstention_is_visible(self):
        del self.words[1]['second_opinion']
        self.assertEqual(self.check()['abstained'], 1)

    def test_wrong_occurrence(self):
        self.words[0]['second_opinion'] = self.words[1].pop('second_opinion')
        with self.assertRaisesRegex(RuntimeError, 'helper span'):
            self.check()

    def test_hidden_alternative(self):
        self.words[1]['other'] = []
        with self.assertRaisesRegex(RuntimeError, 'displayed'):
            self.check()

    def test_must_preserve_source_and_primary(self):
        self.source = 'عَلَم، علم.'
        self.words[0]['text'] = 'عَلَمُ'
        with self.assertRaisesRegex(RuntimeError, 'edition'):
            self.check()
        self.words[0]['text'] = self.primary
        self.source = 'علم، علم.'
        self.reviewed['unexpected'] = True
        with self.assertRaisesRegex(RuntimeError, 'baseline'):
            self.check()

    def test_trace_forwards_input_and_requires_an_actual_helper_call(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            build = work / 'build'
            build.mkdir()
            cli = build / 'crispembed'
            cli.write_text("""#!/usr/bin/env python3
import json, sys
text = sys.stdin.read()
words = []
if text.startswith('طلب'):
    words.append(dict(input=[0, 6], text='طَلَبَ', second_opinion='طَلَبُ', readings=['طَلَبُ']))
print(json.dumps(dict(language='ar', text=text, words=words)))
""")
            cli.chmod(0o700)
            library = build / 'libcrispembed.so'
            library.touch()
            for spec in runner.MODELS.values():
                (work / spec[2]).touch()

            def dart(command, cwd, env):
                self.assertEqual(env['CRISPEMBED_LIBRARY'], str(library))
                self.assertIn('NativeMarker.isIn', command[2].read_text())
                text = command[-1]
                words = [{'text': w} for w in text.rstrip('.').replace('،', '').split()]
                if '--second-opinion=yes' in command:
                    reply = subprocess.check_output([env['CRISPEMBED_EXECUTABLE']], env=env,
                                                    input=text.encode(), timeout=10)
                    self.assertEqual(json.loads(reply)['text'], text)
                return json.dumps({'language': 'ar', 'passages': [{'text': text, 'words': words}]})

            with patch.object(runner, 'checked') as build_step, patch.object(runner, 'capture', dart):
                result = runner.folio_cli(work)
            self.assertEqual(build_step.call_args.args[0][-1], 'crispembed-shared')
            self.assertEqual([r['abstained'] for r in result['cases']], [1, 0])
            self.assertFalse((work / 'helper-trace.json').exists())


if __name__ == '__main__':
    unittest.main()
