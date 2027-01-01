#!/usr/bin/env python3
"""Check ggml's *compiled baseline* in a Windows DLL and/or its CMake cache.

Read PE exports without loading/executing the DLL (works on Linux, no dependencies).
The ggml_cpu_has_* functions report compile-time features, not host CPUID. Reading
these constant leaf functions catches #767 even on an AVX-512 build host. Do NOT
scan the whole DLL for AVX-512 opcodes: guarded VNNI kernels legitimately use them.
This is a baseline attestation, not a proof of every instruction or dispatch path.
Unknown code, missing exports, forwarded exports and malformed PE fail closed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

HIGH = ('avx_vnni', 'avx512', 'avx512_vbmi', 'avx512_vnni', 'avx512_bf16', 'amx_int8')
LOW = ('avx', 'avx2', 'fma', 'f16c')
OPTIONAL = ('bmi2', 'sse3', 'ssse3')
CACHE_HIGH = tuple(x.upper() for x in HIGH) + ('AMX_TILE', 'AMX_BF16')


class PE:
    def __init__(self, data: bytes):
        self.data = data
        if data[:2] != b'MZ':
            raise ValueError('not a PE file')
        pe = self.unpack('<I', 0x3c)[0]
        if self.read(pe, 4) != b'PE\0\0':
            raise ValueError('missing PE signature')
        machine, count, _, _, _, size, _ = self.unpack('<HHIIIHH', pe + 4)
        if machine not in (0x8664, 0x14c):
            raise ValueError('expected x86 or x86-64 PE')
        optional = pe + 24
        magic = self.unpack('<H', optional)[0]
        offset = {0x20b: 112, 0x10b: 96}.get(magic)
        if offset is None or size < offset + 8:
            raise ValueError('invalid PE optional header')
        self.sections = []
        for i in range(count):
            section = optional + size + 40 * i
            virtual_size, rva, raw_size, raw = self.unpack('<IIII', section + 8)
            self.sections.append((rva, raw_size, raw))
        self.export_rva, self.export_size = self.unpack('<II', optional + offset)
        if not self.export_rva or not self.export_size:
            raise ValueError('missing PE export directory')
        exp = self.rva(self.export_rva, 40)
        _, _, _, _, _, _, functions, names, func_rva, name_rva, ord_rva = struct.unpack('<IIHHIIIIIII', exp)
        if names > functions or names > 100000:
            raise ValueError('invalid PE export count')
        self.exports = {}
        for i in range(names):
            name_addr = struct.unpack('<I', self.rva(name_rva + 4 * i, 4))[0]
            name = self.cstring(name_addr)
            ordinal = struct.unpack('<H', self.rva(ord_rva + 2 * i, 2))[0]
            if ordinal >= functions:
                raise ValueError('invalid export ordinal')
            addr = struct.unpack('<I', self.rva(func_rva + 4 * ordinal, 4))[0]
            self.exports[name] = addr

    def read(self, offset: int, size: int) -> bytes:
        if offset < 0 or offset + size > len(self.data):
            raise ValueError('truncated PE')
        return self.data[offset:offset + size]

    def unpack(self, fmt: str, offset: int):
        return struct.unpack(fmt, self.read(offset, struct.calcsize(fmt)))

    def rva(self, address: int, size: int) -> bytes:
        for start, length, offset in self.sections:
            if start <= address and address + size <= start + length:
                return self.read(offset + address - start, size)
        raise ValueError(f'unmapped PE RVA {address:#x}')

    def cstring(self, address: int) -> str:
        value = bytearray()
        for i in range(512):
            c = self.rva(address + i, 1)
            if c == b'\0':
                return value.decode('ascii')
            value.extend(c)
        raise ValueError('unterminated export name')

    def constant(self, name: str) -> int:
        address = self.exports.get(name, self.exports.get('_' + name))
        if not address:
            raise ValueError('missing export ' + name)
        if self.export_rva <= address < self.export_rva + self.export_size:
            raise ValueError('forwarded export ' + name)
        # Release MSVC/clang/GCC leaf encodings. Fail closed on new compiler
        # forms rather than executing arbitrary DLL code or guessing a value.
        code = self.rva(address, 8)
        if code.startswith((b'\x33\xc0\xc3', b'\x31\xc0\xc3')):
            return 0
        if code[0] == 0xb8 and code[5] == 0xc3:
            value = struct.unpack('<I', code[1:5])[0]
            if value in (0, 1):
                return value
        raise ValueError('unrecognized constant probe ' + name + ': ' + code.hex())


def binary_features(path: Path) -> dict[str, int]:
    pe = PE(path.read_bytes())
    return {f: pe.constant('ggml_cpu_has_' + f) for f in (*HIGH, *LOW, *OPTIONAL)}


def check_binary(path: Path, baseline: str) -> dict:
    features = binary_features(path)
    expected = {f: 0 for f in HIGH}
    expected.update({f: int(baseline == 'avx2') for f in LOW})
    if baseline == 'generic':
        expected.update({f: 0 for f in OPTIONAL})
    bad = [f'{k}={features[k]} (expected {v})' for k, v in expected.items() if features[k] != v]
    if bad:
        raise ValueError(f'{path.name}: compiled CPU baseline mismatch: ' + ', '.join(bad))
    return {'file': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'features': features}


def check_cache(path: Path, baseline: str) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        m = re.match(r'^([^/#][^:]*):[^=]+=(.*)$', line)
        if m:
            values[m[1]] = m[2]
    expected = {f'GGML_{f}': 'OFF' for f in ('NATIVE', *CACHE_HIGH)}
    expected.update({f'GGML_{f}': 'ON' if baseline == 'avx2' else 'OFF'
                     for f in ('AVX', 'AVX2', 'FMA', 'F16C', 'SSE42', 'BMI2')})
    # Unset means ggml's default OFF; unlike ISA flags, ALL_VARIANTS need not be cached.
    if values.get('GGML_CPU_ALL_VARIANTS', 'OFF').upper() not in ('OFF', 'FALSE', '0'):
        raise ValueError('single-baseline check cannot attest ALL_VARIANTS')
    for k, v in expected.items():
        if values.get(k, '').upper() != v:
            raise ValueError(f'{path}: expected {k}={v}, got {values.get(k, "missing")}')
    for key, value in values.items():
        if re.match(r'CMAKE_(C|CXX)_FLAGS(?:_|$)', key) and re.search(
            r'-m(?:arch|cpu)=\S+|/arch:AVX(?:512|10)|-mavx(?:512|vnni|10)|-mamx', value, re.I
        ):
            raise ValueError(f'compiler flag overrides baseline: {key}={value}')
        if baseline == 'generic' and re.match(r'CMAKE_(C|CXX)_FLAGS(?:_|$)', key) and re.search(
            r'/arch:(?!SSE2\b)\w+|-m(?:avx|fma|f16c|bmi|sse[34]|ssse3)', value, re.I
        ):
            raise ValueError(f'compiler flag overrides generic baseline: {key}={value}')
    return {k: values[k] for k in expected}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dll', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--baseline', choices=('avx2', 'generic'), default='avx2')
    args = parser.parse_args()
    if not (args.dll or args.cache):
        parser.error('provide --dll and/or --cache')
    try:
        receipt = {'baseline': args.baseline}
        if args.cache:
            receipt['cache'] = check_cache(args.cache, args.baseline)
        if args.dll:
            receipt['binary'] = check_binary(args.dll, args.baseline)
        print(json.dumps(receipt, indent=2))
        print('RESULT: PASS — compiled CPU baseline')
        return 0
    except (ValueError, OSError, struct.error) as error:
        print('RESULT: FAIL — ' + str(error))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
