#!/usr/bin/env python3
"""Configure-only integration tests against the pinned ggml. No model downloads."""
import importlib.util
import json
import platform
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT/'cmake/redistributable-avx2.cmake'
SPEC = importlib.util.spec_from_file_location('cpu_binary', ROOT/'tools/check-cpu-binary.py')
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


@unittest.skipUnless(platform.system() == 'Linux' and platform.machine() in ('x86_64', 'AMD64')
                     and shutil.which('cmake') and (ROOT/'ggml/CMakeLists.txt').exists(),
                     'Linux x86-64, cmake and pinned ggml required')
class CMakeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.build = Path(self.temp.name)

    def configure(self, *args, root=False):
        command=['cmake','-S',str(ROOT if root else ROOT/'ggml'),'-B',str(self.build),
                 '-DGGML_BUILD_TESTS=OFF','-DGGML_BUILD_EXAMPLES=OFF',
                 '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',*args]
        if root:
            command += ['-DCRISPASR_BUILD_TESTS=OFF','-DCRISPASR_BUILD_EXAMPLES=OFF',
                        '-DCRISPASR_BUILD_SERVER=OFF','-DCRISPASR_NO_C2PA_NATIVE=ON']
        result=subprocess.run(command,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        return (self.build/'CMakeCache.txt').read_text()

    def test_seed_clears_stale_high_isa_and_preserves_dispatch(self):
        # Seed the reused cache with every prohibited ISA knob, just as a build
        # formerly configured on an AVX-512 host might leave it.
        self.configure('-DGGML_NATIVE=ON',*[f'-DGGML_{f}=ON' for f in CHECK.CACHE_HIGH])
        self.configure('-C',str(SEED),'-DGGML_LLAMAFILE=ON')
        CHECK.check_cache(self.build/'CMakeCache.txt','avx2')
        commands=json.loads((self.build/'compile_commands.json').read_text())
        base=[c for c in commands if c['file'].endswith('/ggml-cpu.c')][0]['command']
        self.assertIn('-mavx2',base)
        for forbidden in ('-march=native','-mavx512','-mamx'):
            self.assertNotIn(forbidden,base)
        for source in ('repack-avx512vnni.cpp','tiled-avx512vnni.cpp','sgemm-avx512vnni.cpp'):
            selected=[c for c in commands if c['file'].endswith('/'+source)]
            self.assertEqual(len(selected),1,source)
            self.assertIn('-mavx512vnni',selected[0]['command'])

    def test_generic_root_option_still_disables_optional_isa(self):
        self.configure('-DCRISPASR_PORTABLE_CPU=ON',root=True)
        CHECK.check_cache(self.build/'CMakeCache.txt','generic')

    def test_explicit_avx512_and_all_variants_remain_available(self):
        cache=self.configure('-DGGML_NATIVE=OFF','-DGGML_AVX512=ON')
        self.assertIn('GGML_AVX512:BOOL=ON',cache)
        cache=self.configure('-DGGML_BACKEND_DL=ON','-DGGML_CPU_ALL_VARIANTS=ON')
        self.assertIn('GGML_CPU_ALL_VARIANTS:BOOL=ON',cache)
        commands=json.loads((self.build/'compile_commands.json').read_text())
        baseline=[c for c in commands if 'ggml-cpu-x64.dir' in c['command']]
        optimized=[c for c in commands if 'ggml-cpu-skylakex.dir' in c['command']]
        self.assertTrue(baseline)
        self.assertTrue(optimized)
        self.assertTrue(all('-mavx512' not in c['command'] for c in baseline))

    def test_local_native_default_is_unchanged(self):
        self.assertIn('GGML_NATIVE:BOOL=ON',self.configure())


if __name__ == '__main__':
    unittest.main()
