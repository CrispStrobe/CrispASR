#!/usr/bin/env python3
"""Bounded byte audit of one pinned source/converted tensor; never inference."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import urllib.error
import urllib.parse
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[2]
CAP = 4 << 20
REVISION = '27cace36991425c1836e6c5bc7ed1010a313c74e'
WEIGHT_SHA = 'e64bba564f1a50277c1731e5b7a4722a8fa6c1bde0c3da4759f642dec0533002'
WEIGHT_SIZE = 3235581408
SOURCE_NAME = 'model.encoder.conv1.bias'
TARGET_NAME = 'encoder.conv1.bias'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_bias_prefix(data):
    """Parse only bounded bytes already supplied by the caller."""
    require(len(data) <= CAP, 'Prefix exceeds byte cap')
    position = 0

    def take(size):
        nonlocal position
        require(0 <= size <= CAP and position + size <= len(data), 'Prefix truncated before target tensor')
        result = data[position:position + size]
        position += size
        return result

    def integer():
        return struct.unpack('<i', take(4))[0]

    header = struct.unpack('<12i', take(48))
    require(header[0] == 0x67676d6c and header[1] == 51866 and header[5] == 32
            and header[9] == 4 and header[10:] == (128, 1), 'Unexpected pinned model header')
    mel_bands, mel_bins = integer(), integer()
    require(mel_bands == 128 and 0 < mel_bins <= 4096, 'Invalid filter shape')
    take(mel_bands * mel_bins * 4)
    require(integer() == header[1], 'Unexpected vocabulary size')
    for _ in range(header[1]):
        length = integer()
        require(0 <= length <= 4096, 'Invalid vocabulary entry length')
        take(length)
    while True:
        dimensions, name_size, ftype = integer(), integer(), integer()
        require(1 <= dimensions <= 4 and 0 < name_size <= 512 and ftype in (0, 1),
                'Invalid tensor metadata')
        shape = [integer() for _ in range(dimensions)]
        require(all(0 < n <= (1 << 20) for n in shape), 'Invalid tensor dimensions')
        count = math.prod(shape)
        require(count <= (1 << 31), 'Tensor element bound exceeded')
        name = take(name_size).decode('utf-8')
        offset = position
        payload = take(count * (4 if ftype == 0 else 2))
        if name == TARGET_NAME:
            require(ftype == 0 and count == 1280, 'Target bias must contain1280 F32 values')
            return payload, {'header': list(header), 'tensor_shape': shape,
                             'tensor_ftype': ftype, 'payload_offset': offset,
                             'prefix_bytes_parsed': position}


def compare_bias(source, converted):
    require(len(source) == len(converted) == 1280 * 4, 'Wrong bias byte size')
    values = struct.unpack('<1280f', source)
    require(all(math.isfinite(x) for x in values), 'Nonfinite source bias')
    rounded = struct.pack('<1280f', *(struct.unpack('<e', struct.pack('<e', x))[0] for x in values))
    actual = struct.unpack('<1280f', converted)
    require(all(math.isfinite(x) for x in actual), 'Nonfinite converted bias')
    return {'elements': 1280, 'source_f32_sha256': hashlib.sha256(source).hexdigest(),
            'converted_f32_sha256': hashlib.sha256(converted).hexdigest(),
            'half_then_float_sha256': hashlib.sha256(rounded).hexdigest(),
            'matches_source_f32': converted == source,
            'matches_half_then_float': converted == rounded,
            'changed_elements': sum(x != y for x, y in zip(values, actual)),
            'maximum_absolute_error': max(abs(x-y) for x, y in zip(values, actual))}


def resolve_source(helper):
    url = f'https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo/resolve/{REVISION}/model.safetensors?download=true'
    opener = urllib.request.build_opener(helper.NoRedirect()).open
    try:
        response = opener(urllib.request.Request(url), timeout=30)
    except urllib.error.HTTPError as error:
        try:
            require(error.code in (302, 307), 'Pinned HF source did not redirect')
            require(error.headers.get('X-Linked-Etag', '').strip('"') == WEIGHT_SHA,
                    'Pinned HF linked SHA differs')
            require(int(error.headers.get('X-Linked-Size', '0')) == WEIGHT_SIZE,
                    'Pinned HF linked size differs')
            location = error.headers.get('Location', '')
        finally:
            error.close()
    else:
        response.close()
        raise ValueError('Pinned HF resolver did not provide immutable linked identity')
    parsed = urllib.parse.urlsplit(location)
    require(parsed.scheme == 'https' and parsed.hostname and
            parsed.hostname.endswith(('.hf.co', '.huggingface.co')) and
            not parsed.username and not parsed.password, 'Unexpected HF storage redirect')
    return helper.HttpRanges(location, WEIGHT_SIZE)


def probe(check_converter=False, repaired=False):
    helper = load_module('evidence_helper', ROOT/'tools/kaggle/thewhisper-623-logit-audit/audit.py')
    if repaired:
        # A second immutable profile, not relaxed identity checks. These are
        # the independently verified repaired producer and COMPLETE manifest.
        helper.SOURCE_COMMIT = '6486d6f8090b832e142e5d25205fc897137dcc1c'
        helper.PRODUCER = {'run': 47048610521, 'conclusion': 'success', 'id': 15693267104,
                           'name': 'heavy-47048610521', 'bytes': 1494404386,
                           'sha256': 'eeb9d6632b853fece6ef32cea35d2c6cf3932ecbcb2b5b4d031c5d26751b005d'}
        helper.MANIFEST_SHA256 = '9b853787ad8b9f50881641933efcd307de2bca93c410dabf308e939238f15ae3'
        helper.MODEL_SHA256 = '8f2db0786bdf237c7f69039ddf56ca49fe7383e550e9393a5eca1e87c13383d3'
    # Resolve credentials in the caller, before this process's address-space
    # cap; Go's CLI reserves a much larger virtual arena even for tiny requests.
    token = os.environ.get('GH_TOKEN', '').strip()
    require(bool(token), 'Supply GH_TOKEN in the caller environment before applying the memory cap')
    opener = urllib.request.build_opener(helper.NoRedirect()).open
    helper._verify_metadata(token, helper.PRODUCER, opener)
    archive_url = helper._archive_url(token, helper.PRODUCER['id'], opener)
    del token
    ranges = helper.HttpRanges(archive_url, helper.PRODUCER['bytes'])
    archive = helper.RangeZip(ranges)
    manifest_raw = archive.member('prepared/manifest.json')
    require(hashlib.sha256(manifest_raw).hexdigest() == helper.MANIFEST_SHA256, 'Manifest changed')
    manifest = json.loads(manifest_raw)
    entry = archive.entries['prepared/model.bin']
    raw_name, needed, flags, method, _, packed, unpacked, local = entry
    values = helper.LOCAL.unpack(ranges.at(local, helper.LOCAL.size))
    sig, version, local_flags, local_method, _, _, _, _, _, names, extra = values
    require(sig == b'PK\x03\x04' and (version, local_flags, local_method) == (needed, flags, method),
            'Model local/central ZIP headers disagree')
    require(names <= 4096 and extra <= 65535, 'Excessive ZIP header')
    tail = ranges.at(local + helper.LOCAL.size, names + extra)
    require(tail[:names] == raw_name == b'prepared/model.bin', 'Model ZIP filename differs')
    helper.extras(tail[names:])
    start = local + helper.LOCAL.size + names + extra
    require(start + packed <= archive.cd_offset and unpacked > CAP, 'Invalid model ZIP extent')
    compressed = ranges.at(start, min(CAP, packed))
    if method == 8:
        prefix = zlib.decompressobj(-15).decompress(compressed, CAP)
    else:
        require(method == 0, 'Unsupported ZIP model method')
        prefix = compressed
    converted, binary = parse_bias_prefix(prefix)

    source_ranges = resolve_source(helper)
    header_size = struct.unpack('<Q', source_ranges.at(0, 8))[0]
    require(0 < header_size <= 2 << 20, 'Safetensors header exceeds bound')
    tensor_header = json.loads(source_ranges.at(8, header_size))[SOURCE_NAME]
    require(tensor_header['dtype'] == 'F32' and tensor_header['shape'] == [1280],
            'Pinned source bias type/shape differs')
    first, last = tensor_header['data_offsets']
    require(0 <= first < last and last-first == 5120, 'Invalid source bias offsets')
    source = source_ranges.at(8 + header_size + first, last-first)
    result = {'schema': 'crispasr.thewhisper.tensor-prefix.v2',
              'profile': 'repaired' if repaired else 'original',
              'artifact_source_commit': manifest['source_commit'], 'producer_run': helper.PRODUCER['run'],
              'artifact': helper.PRODUCER['id'], 'model_repo': manifest['model_repo'],
              'model_revision': REVISION, 'source_weights_sha256': WEIGHT_SHA,
              'declared_converted_model_sha256': manifest['model_sha256'],
              'producer_converter_sha256': manifest['code']['converter_sha256'],
              'current_converter_sha256': hashlib.sha256((ROOT/'models/convert-h5-to-ggml.py').read_bytes()).hexdigest(),
              'probe_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'tensor': SOURCE_NAME, 'source_dtype': tensor_header['dtype'],
              'source_shape': tensor_header['shape'], 'converted': binary,
              'comparison': compare_bias(source, converted),
              'archive_body_bytes_read': ranges.body_bytes, 'source_body_bytes_read': source_ranges.body_bytes,
              'full_model_downloaded': False, 'model_executed': False,
              'full_model_crc_sha_independently_verified': False,
              'identity': 'Owned archive metadata/manifest and pinned HF linked SHA/size; bounded tensor bytes only',
              'korean_runtime_fix_proven': False}
    if check_converter:
        os.environ['CRISPASR_TEST_REAL_NUMPY'] = '1'
        controls = load_module('converter_controls', ROOT/'tests/test_whisper_converter_precision.py')
        require(controls.NUMPY.__version__ == '1.26.4', 'Pinned NumPy1.26.4 required')
        output = controls.convert({SOURCE_NAME: controls.Array(struct.unpack('<1280f', source), (1280,))}, True)
        corrected = output[TARGET_NAME]
        require(corrected[0] == 0 and corrected[2] == source, 'Current converter does not preserve source bias')
        result['current_converter_actual_numpy_preserves_source'] = True
    return result


def main():
    import resource
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-converter', action='store_true')
    parser.add_argument('--repaired', action='store_true', help='Inspect the pinned repaired producer')
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_AS, (192 << 20, 192 << 20))
    try:
        result = probe(args.check_converter, args.repaired)
    except Exception as error:
        # Never log signed storage URLs, request headers or credentials.
        result = {'failed': True, 'error_type': type(error).__name__}
        if isinstance(error, ValueError):
            result['reason'] = str(error)
        if isinstance(error, urllib.error.HTTPError):
            result['http_status'] = error.code
        args.output.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result))
        raise SystemExit(1)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
