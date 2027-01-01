#!/usr/bin/env python3
"""Cheap configuration and real PE byte regressions for #767; no GPU/models."""
import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


workflow = load('check-release-portable-cpu')
binary = load('check-cpu-binary')


def pe_fixture(features, bits=64):
    """Minimal valid PE32/PE32+ export table with Release compiler leaf code.

    Also contains EVEX bytes outside the probes: their presence alone must not
    reject a CPU DLL with separately dispatched optimized kernels.
    """
    data = bytearray(0x2000)
    data[:2] = b'MZ'
    struct.pack_into('<I', data, 0x3c, 0x80)
    data[0x80:0x84] = b'PE\0\0'
    size = 240 if bits == 64 else 224
    struct.pack_into('<HHIIIHH', data, 0x84, 0x8664 if bits == 64 else 0x14c, 1, 0, 0, 0, size, 0x2002)
    struct.pack_into('<H', data, 0x98, 0x20b if bits == 64 else 0x10b)
    struct.pack_into('<II', data, 0x98 + (112 if bits == 64 else 96), 0x1000, 0x600)
    section = 0x98 + size
    data[section:section+8] = b'.text\0\0\0'
    struct.pack_into('<IIII', data, section+8, 0x1e00, 0x1000, 0x1e00, 0x200)
    struct.pack_into('<I', data, section+36, 0x60000020)
    names = ['ggml_cpu_has_' + f for f in features]
    struct.pack_into('<IIHHIIIIIII', data, 0x200, 0, 0, 0, 0, 0, 1, len(names), len(names), 0x1040, 0x1080, 0x10c0)
    cursor = 0x300
    for i, (name, value) in enumerate(zip(names, features.values())):
        struct.pack_into('<I', data, 0x240 + i*4, 0x1800 + i*16)
        struct.pack_into('<I', data, 0x280 + i*4, cursor + 0xe00)
        struct.pack_into('<H', data, 0x2c0 + i*2, i)
        encoded = name.encode() + b'\0'
        data[cursor:cursor+len(encoded)] = encoded
        cursor += len(encoded)
        code = b'\xb8\x01\0\0\0\xc3' if value else b'\x33\xc0\xc3'
        data[0xa00+i*16:0xa00+i*16+len(code)] = code
    data[0xd00:0xd06] = b'\x62\xf1\x7c\x48\x58\xc0'  # vaddps zmm0,zmm0,zmm0
    return data


class BinaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'ggml-cpu.dll'
        self.features = dict.fromkeys(binary.HIGH, 0) | dict.fromkeys(binary.LOW, 1) | dict.fromkeys(binary.OPTIONAL, 0)

    def write(self, features=None, bits=64):
        self.path.write_bytes(pe_fixture(features or self.features, bits))
        return self.path

    def test_avx2_pe32_and_pe64_allow_optimized_code(self):
        for bits in (32, 64):
            with self.subTest(bits=bits):
                self.assertEqual(binary.check_binary(self.write(bits=bits), 'avx2')['features'], self.features)

    def test_reported_native_avx512_dll_is_rejected(self):
        self.features['avx512'] = 1
        with self.assertRaisesRegex(ValueError, 'avx512=1'):
            binary.check_binary(self.write(), 'avx2')

    def test_every_high_baseline_feature_is_rejected(self):
        for f in binary.HIGH:
            with self.subTest(feature=f), self.assertRaisesRegex(ValueError, f+'=1'):
                binary.check_binary(self.write(self.features | {f: 1}), 'avx2')

    def test_generic_and_avx2_are_distinct_contracts(self):
        path = self.write(dict.fromkeys(self.features, 0))
        binary.check_binary(path, 'generic')
        with self.assertRaisesRegex(ValueError, 'avx2=0'):
            binary.check_binary(path, 'avx2')
        with self.assertRaisesRegex(ValueError, 'avx=1'):
            binary.check_binary(self.write(), 'generic')

    def test_missing_export_fails_closed(self):
        del self.features['avx512']
        with self.assertRaisesRegex(ValueError, 'missing export'):
            binary.check_binary(self.write(), 'avx2')

    def test_unknown_probe_fails_closed(self):
        data = pe_fixture(self.features)
        data[0xa00] = 0xcc
        self.path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'unrecognized constant probe'):
            binary.check_binary(self.path, 'avx2')

    def test_forwarded_export_fails_closed(self):
        data = pe_fixture(self.features)
        struct.pack_into('<I', data, 0x240, 0x1200)
        self.path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'forwarded export'):
            binary.check_binary(self.path, 'avx2')

    def test_truncated_and_non_pe_fail_closed(self):
        for data in (b'', b'MZ', pe_fixture(self.features)[:512]):
            self.path.write_bytes(data)
            with self.assertRaises(ValueError):
                binary.check_binary(self.path, 'avx2')

    def test_cache_missing_or_native_flags_rejected(self):
        cache = Path(self.temp.name)/'CMakeCache.txt'
        values = {'GGML_'+f: 'OFF' for f in ('NATIVE', *binary.CACHE_HIGH)}
        values.update({'GGML_'+f: 'ON' for f in ('AVX','AVX2','FMA','F16C','SSE42','BMI2')})
        def write(extra=''):
            cache.write_text(''.join(f'{k}:BOOL={v}\n' for k,v in values.items())+extra)
        write()
        binary.check_cache(cache, 'avx2')
        write('CMAKE_CXX_FLAGS:STRING=/arch:AVX512\n')
        with self.assertRaisesRegex(ValueError, 'compiler flag'):
            binary.check_cache(cache, 'avx2')
        values['GGML_NATIVE']='ON';write()
        with self.assertRaisesRegex(ValueError, 'GGML_NATIVE'):
            binary.check_cache(cache, 'avx2')
        del values['GGML_NATIVE'];write()
        with self.assertRaisesRegex(ValueError, 'missing'):
            binary.check_cache(cache, 'avx2')


class ConfigurationTests(unittest.TestCase):
    def errors(self, command, name='windows-cublas'):
        return [e for args in workflow.configure_commands(command) for e in workflow.command_errors(args, name)]

    def test_all_current_workflows_pass(self):
        for name in workflow.WORKFLOWS:
            with self.subTest(workflow=name):
                _, errors = workflow.audit(ROOT/'.github/workflows'/name)
                self.assertEqual(errors, [])

    def test_comments_and_other_configures_cannot_mask_native(self):
        self.assertTrue(self.errors('# GGML_NATIVE=OFF\ncmake -S . -B bad'))
        self.assertTrue(self.errors('cmake -S . -B good -DGGML_NATIVE=OFF\ncmake -S . -B bad'))
        self.assertTrue(self.errors('cmake -S . -B bad # -DGGML_NATIVE=OFF'))
        self.assertTrue(self.errors('cmake -S . -B bad\necho GGML_NATIVE=OFF'))

    def test_shell_forms_and_quoted_semicolons(self):
        for cont in ('\\','^','`'):
            with self.subTest(continuation=cont):
                self.assertFalse(self.errors(f'cmake -S . -B build {cont}\n -C {workflow.SEED} {cont}\n -DCMAKE_CUDA_ARCHITECTURES="61-real;80-virtual"'))

    def test_last_definition_wins_and_cache_type_accepted(self):
        self.assertTrue(self.errors('cmake -S . -B b -DGGML_NATIVE=OFF -DGGML_NATIVE:BOOL=ON'))
        self.assertFalse(self.errors('cmake -S . -B b -D GGML_NATIVE:BOOL=OFF'))
        self.assertTrue(self.errors(f'cmake -S . -B b -C {workflow.SEED} -DGGML_NATIVE=ON'))
        self.assertTrue(self.errors(f'cmake -S . -B b -C {workflow.SEED} -DGGML_AVX512=ON'))
        self.assertFalse(self.errors(f'cmake -S . -B b -DGGML_NATIVE=ON -C {workflow.SEED}'))

    def test_optimized_profiles_and_legacy_preserved(self):
        for command,name in [('cmake -B b -DGGML_NATIVE=OFF -DGGML_AVX512=ON','build-avx512'),
                             ('cmake -B b -DCRISPASR_PORTABLE_CPU=ON','cpu-legacy'),
                             ('cmake -B b -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON','cuda')]:
            self.assertFalse(self.errors(command,name))
        self.assertTrue(self.errors('cmake -B b -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON'))
        self.assertTrue(self.errors('cmake -B b -DGGML_NATIVE=OFF -DGGML_AVX512=ON'))

    def test_compiler_override_rejected(self):
        self.assertTrue(self.errors('cmake -B b -DGGML_NATIVE=OFF -DCMAKE_CXX_FLAGS=-march=native'))

    def test_development_regression_and_gate_order(self):
        for name in workflow.WORKFLOWS:
            doc=yaml.safe_load((ROOT/'.github/workflows'/name).read_text())
            for job,data in doc['jobs'].items():
                steps=data.get('steps',[])
                gates=[i for i,s in enumerate(steps) if 'tools/check-cpu-binary.py' in s.get('run','')]
                if 'windows' not in str(data.get('runs-on','')):continue
                if name=='build.yml' and job not in workflow.DEVELOPMENT_JOBS:continue
                self.assertEqual(len(gates),1,(name,job))
                gate=gates[0]
                self.assertIn('if ($LASTEXITCODE -ne 0)',steps[gate]['run'])
                if job not in {'build-windows-cpu','build-windows-cpu-legacy'}:
                    self.assertIn('--dll ',steps[gate]['run'])
                for i,s in enumerate(steps):
                    if 'upload-artifact@' in s.get('uses','') or 'Compress-Archive' in s.get('run',''):
                        self.assertLess(gate,i,(name,job))
        doc=yaml.safe_load((ROOT/'.github/workflows/build.yml').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'build.yml'
            for job in workflow.DEVELOPMENT_JOBS:
                mutated=yaml.safe_load(yaml.safe_dump(doc))
                for step in mutated['jobs'][job]['steps']:
                    if 'run' in step:step['run']=step['run'].replace('-C '+workflow.SEED,'')
                path.write_text(yaml.safe_dump(mutated))
                self.assertTrue(workflow.audit(path)[1],job)


if __name__ == '__main__':
    unittest.main()
