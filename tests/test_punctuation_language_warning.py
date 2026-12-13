"""Exercise the CLI's managed-model language diagnostic without inference.

The production warning function, alias resolver and CJK lookup run unchanged.
Only the CLI parameter container is reduced to the fields the warning reads.
Every case also verifies model selection and alignment options are unchanged.
"""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from test_session_utf8 import definition

ROOT = Path(__file__).resolve().parents[1]


class PunctuationLanguageWarning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (ROOT / 'examples/cli/crispasr_run.cpp').read_text()
        setup_start = source.index(
            '    const crispasr_punc_spec punc_spec = crispasr_resolve_punc_model(params.punc_model);')
        setup_end = source.index('    std::unique_ptr<fireredpunc_context', setup_start)
        loader_preface = source[setup_start:setup_end]
        code = r'''
#include <cstdio>
#include <string>
#include "crispasr_punc_model.h"
struct whisper_params {
    std::string punc_model, language, source_lang, target_lang;
    std::string translate_model, translate_backend, translate_source_lang, translate_target_lang;
    bool no_prints = false, detect_language = false, translate = false, live_translate = false;
    std::string aligner_model = "qwen3-forced-aligner.gguf";
    bool force_aligner = false;
};
'''
        code += definition(source, 'static void crispasr_warn_punc_language(')
        code += r'''
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    whisper_params p;
    p.punc_model = argv[1]; p.language = argv[2];
    const std::string mode = argv[3];
    if (mode == "detect") p.detect_language = true;
    if (mode == "translate") p.translate = true;
    if (mode == "source") p.source_lang = "en";
    if (mode == "target") p.target_lang = "en";
    if (mode == "live") p.live_translate = true;
    if (mode == "tr-model") p.translate_model = "translator.gguf";
    if (mode == "tr-backend") p.translate_backend = "m2m100";
    if (mode == "tr-source") p.translate_source_lang = "en";
    if (mode == "tr-target") p.translate_target_lang = "en";
    if (mode == "quiet") p.no_prints = true;
    if (mode == "force") p.force_aligner = true;
    const auto before = crispasr_resolve_punc_model(p.punc_model);
    const auto original = p;
    const whisper_params& params = p;
    // PRODUCTION_PUNC_LOADER_PREFACE
    // This marker represents the following model-load phase. The extracted
    // production preface must warn before reaching it, without loading a model.
    if (mode == "load-order") std::fprintf(stderr, "[probe] punctuation load begins\n");
    const auto after = crispasr_resolve_punc_model(p.punc_model);
    if (before.kind != after.kind || before.cache_filename != after.cache_filename ||
        before.url != after.url || before.direct_path != after.direct_path ||
        punc_spec.kind != before.kind || punc_spec.url != before.url ||
        punc_spec.cache_filename != before.cache_filename || punc_spec.direct_path != before.direct_path ||
        p.punc_model != original.punc_model || p.language != original.language ||
        p.aligner_model != original.aligner_model || p.force_aligner != original.force_aligner) {
        std::fprintf(stderr, "diagnostic changed model selection or alignment options\n");
        return 3;
    }
}
'''
        code = code.replace('// PRODUCTION_PUNC_LOADER_PREFACE', loader_preface)
        cls.temp = tempfile.TemporaryDirectory(prefix='punc-language-')
        path = Path(cls.temp.name)
        (path / 'probe.cpp').write_text(code)
        cls.binary = path / 'probe'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O1',
                        *shlex.split(os.environ.get('CXXFLAGS', '')),
                        '-I' + str(ROOT / 'src'), str(path / 'probe.cpp'), '-o', str(cls.binary)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def check_case(self, model, language, mode='plain', warns=False):
        run = subprocess.run([str(self.binary), model, language, mode], capture_output=True, text=True, timeout=5)
        self.assertEqual(run.returncode, 0, run.stderr)
        if warns:
            self.assertIn('warning: --punc-model punctuate-all', run.stderr)
            self.assertIn('no documented support', run.stderr)
            self.assertIn('whitespace-separated words', run.stderr)
            self.assertIn('Continuing with the requested model', run.stderr)
            self.assertIn('--punc-model none to retain native punctuation', run.stderr)
        else:
            self.assertEqual(run.stderr, '')

    def test_known_cjk_codes_and_names_warn(self):
        for language in ('ja', 'jpn', 'japanese', 'Japanese', 'JA',
                         'zh', 'zho', 'chi', 'chinese', 'Chinese', 'ko', 'kor', 'korean', 'KOREAN'):
            with self.subTest(language=language):
                self.check_case('punctuate-all', language, warns=True)

    def test_all_documented_languages_have_no_warning(self):
        for language in ('en', 'de', 'fr', 'es', 'bg', 'it', 'pl', 'nl', 'cs', 'pt', 'sk', 'sl'):
            with self.subTest(language=language):
                self.check_case('punctuate-all', language)

    def test_unknown_or_automatic_language_is_not_guessed(self):
        for language in ('', 'auto', 'AUTO', 'und', 'unknown', 'ja-JP', 'japan', 'xx', 'ru'):
            with self.subTest(language=language):
                self.check_case('punctuate-all', language)

    def test_other_aliases_and_local_models_have_no_capability_claim(self):
        for model in ('', 'none', 'off', 'auto', 'firered', 'fullstop', 'pcs', 'pcs-q4k', 'pcs-q4k-imatrix',
                      'custom-model', 'Punctuate-All', 'punctuate-all-q4_k.gguf',
                      '/models/punctuate-all-custom.gguf', r'C:\models\punctuate-all.gguf'):
            with self.subTest(model=model):
                self.check_case(model, 'ja')

    def test_detection_and_ambiguous_translation_suppress_warning(self):
        for mode in ('detect', 'translate', 'source', 'target', 'live',
                     'tr-model', 'tr-backend', 'tr-source', 'tr-target'):
            with self.subTest(mode=mode):
                self.check_case('punctuate-all', 'ja', mode)

    def test_quiet_suppresses_configuration_warning(self):
        self.check_case('punctuate-all', 'ja', 'quiet')

    def test_explicit_aligner_override_does_not_change_warning(self):
        self.check_case('punctuate-all', 'ja', 'force', warns=True)

    def test_warning_precedes_punctuation_load(self):
        run = subprocess.run([str(self.binary), 'punctuate-all', 'ja', 'load-order'],
                             capture_output=True, text=True, timeout=5)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertLess(run.stderr.index('warning: --punc-model'), run.stderr.index('[probe] punctuation load begins'))


if __name__ == '__main__':
    unittest.main()
