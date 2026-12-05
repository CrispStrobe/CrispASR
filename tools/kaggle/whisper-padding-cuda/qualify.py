#!/usr/bin/env python3
"""Pinned native CUDA qualification orchestration; measurement hook is root-owned."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import resource
import shlex
import shutil
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

VERSION = 'whisper-padding-cuda-v5'
SOURCE = 'e361fa2b7b1087ad2ee6ca2f995a156c4c5bfa71'
PRODUCER_SOURCE = 'd74094353cb83fe64d75fe5586f1097daee737cb'
PRODUCER_RUN = 47101165606
ARTIFACT_ID = 15716706516
ARCHIVE_BYTES = 1494404328
ARCHIVE_SHA = 'fcfaf1d9d8374ed3c78d70c8728d8cf93a3a354ad1268a5bfe6dcdd499765ef9'
MANIFEST_SHA = '358ce74c6bde38e3b9ef87340a1b93d17aea8357c0d57393b58c7151c2d0d473'
MODEL_SHA = '8f2db0786bdf237c7f69039ddf56ca49fe7383e550e9393a5eca1e87c13383d3'
API = 'https://api.github.com/repos/CrispStrobe/CrispASR/'
GIB = 1024 ** 3
DEADLINE = None


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_path(root, name):
    require(isinstance(name, str) and name and '\\' not in name
            and all(part not in ('', '.', '..') for part in name.split('/')), 'Unsafe archive/manifest path')
    path = PurePosixPath(name)
    require(not path.is_absolute(), 'Unsafe archive/manifest path')
    target = root.joinpath(*path.parts)
    require(target.resolve().is_relative_to(root.resolve()), 'Path escapes root')
    return target


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def api_request(token, route, redirect=False):
    # Authenticated requests are restricted to this owned repository and never follow redirects.
    require(route and not route.startswith('/') and '..' not in route.split('/'), 'Invalid API route')
    request = urllib.request.Request(API + route, headers={
        'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json',
        'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': VERSION})
    try:
        response = urllib.request.build_opener(NoRedirect).open(request, timeout=60)
    except urllib.error.HTTPError as error:
        if redirect and error.code in (301, 302, 303, 307, 308):
            url = error.headers.get('Location', '')
            parsed = urllib.parse.urlsplit(url)
            require(parsed.scheme == 'https' and parsed.hostname and not parsed.username
                    and not parsed.password and not parsed.fragment, 'Invalid artifact redirect')
            error.close()
            return url
        code = error.code
        error.close()
        raise RuntimeError('Owned GitHub API HTTP ' + str(code)) from None
    with response:
        require(not redirect, 'Expected signed artifact redirect')
        body = response.read(2 * 1024 * 1024 + 1)
        require(len(body) <= 2 * 1024 * 1024, 'API metadata too large')
        return json.loads(body)


def download_artifact(token, destination):
    run = api_request(token, f'actions/runs/{PRODUCER_RUN}')
    require(run.get('head_sha') == PRODUCER_SOURCE and run.get('conclusion') == 'success'
            and run.get('status') == 'completed' and run.get('repository', {}).get('full_name') == 'CrispStrobe/CrispASR',
            'Producer ownership/source/terminal identity mismatch')
    item = api_request(token, f'actions/artifacts/{ARTIFACT_ID}')
    require(item.get('id') == ARTIFACT_ID and item.get('name') == f'heavy-{PRODUCER_RUN}'
            and item.get('size_in_bytes') == ARCHIVE_BYTES and not item.get('expired')
            and item.get('workflow_run', {}).get('id') == PRODUCER_RUN,
            'Artifact ownership/name/run/size mismatch')
    require(item.get('digest') == 'sha256:' + ARCHIVE_SHA, 'Artifact official digest mismatch')
    url = api_request(token, f'actions/artifacts/{ARTIFACT_ID}/zip', redirect=True)
    # New request, no Authorization header and no credential-bearing opener.
    try:
        response = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': VERSION}), timeout=180)
    except Exception:
        raise RuntimeError('Signed artifact download failed (URL withheld)') from None
    total = 0
    digest = hashlib.sha256()
    with response, destination.open('xb') as stream:
        require(response.status == 200 and int(response.headers.get('Content-Length', '-1')) == ARCHIVE_BYTES,
                'Archive HTTP status/length mismatch')
        while total < ARCHIVE_BYTES:
            require(DEADLINE is None or time.monotonic() < DEADLINE, 'Worker budget expired during download')
            block = response.read(min(1024 * 1024, ARCHIVE_BYTES - total))
            require(bool(block), 'Archive truncated')
            total += len(block)
            digest.update(block)
            stream.write(block)
        require(not response.read(1), 'Archive exceeds expected size')
    require(total == ARCHIVE_BYTES and digest.hexdigest() == ARCHIVE_SHA, 'Archive byte/hash mismatch')
    return {'id': ARTIFACT_ID, 'bytes': total, 'sha256': digest.hexdigest()}


def unpack(archive, destination):
    destination.mkdir()
    with zipfile.ZipFile(archive) as source:
        items = source.infolist()
        require(len(items) <= 10000 and sum(item.file_size for item in items) <= 6 * GIB,
                'Archive extraction budget exceeded')
        seen = set()
        for item in items:
            require(item.filename not in seen and not (item.flag_bits & 1), 'Duplicate/encrypted archive member')
            seen.add(item.filename)
            mode = item.external_attr >> 16
            require(not stat.S_ISLNK(mode) and (not stat.S_IFMT(mode) or stat.S_ISREG(mode) or stat.S_ISDIR(mode)),
                    'Unsupported archive member type')
            target = safe_path(destination, item.filename.rstrip('/') if item.is_dir() else item.filename)
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open(item) as incoming, target.open('xb') as outgoing:
                    shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
                require(target.stat().st_size == item.file_size, 'Extracted byte count mismatch')


def guard(scratch):
    mem = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    available = int(mem['MemAvailable'].split()[0]) * 1024
    # Respect an effective cgroup ceiling as well as host availability.
    groups = Path('/proc/self/cgroup').read_text().splitlines()
    for line in groups:
        if line.startswith('0::'):
            group = Path('/sys/fs/cgroup') / line[3:].lstrip('/')
            for parent in [group, *group.parents]:
                if parent == Path('/sys/fs'):
                    break
                maximum, current = parent / 'memory.max', parent / 'memory.current'
                if maximum.is_file() and current.is_file() and maximum.read_text().strip() != 'max':
                    available = min(available, int(maximum.read_text()) - int(current.read_text()))
    state = {'effective_available_bytes': available, 'disk_free_bytes': shutil.disk_usage(scratch).free}
    require(available >= 7 * GIB, 'Need projected6GiB CUDA build plus1GiB memory reserve')
    require(state['disk_free_bytes'] >= 12 * GIB, 'Need at least 12 GiB free scratch')
    return state


PROBE_SOURCE_SHA = 'e63ea05040961bd25f255bd32add063e7d1a4525dc59236c3de08e865775d356'
SESSION_SOURCE_SHA = '60763d19be58faeb154fc287b184dc0f21ae139b3b2e4070b1500e00d0bf2780'
NODE = re.compile(r'^node #\s*\d+ \(\s*([^)]+)\): .*? \([^)]*\) \[\s*(\S+)\s+[^]]*\]\s+use=\d+,c=([01]):')


def replace_once(text, old, new):
    require(text.count(old) == 1, 'Pinned measurement source no longer matches transformation')
    return text.replace(old, new)


def cuda_probe_source(text):
    require(hashlib.sha256(text.encode()).hexdigest() == PROBE_SOURCE_SHA, 'Probe preimage SHA mismatch')
    text = replace_once(text, '#include "crispasr.h"', '#include "crispasr.h"\n#include "crispasr_session.h"')
    text = replace_once(text, 'params->use_gpu = false;',
                        'crispasr_set_gpu_backend("cuda");\n        params->use_gpu = true;\n        params->flash_attn = true;')
    for phase, call in [('ENCODE', '        check(whisper_encode(context.get(), 0, threads) == 0, "whisper_encode failed");'),
                        ('DECODE', '        check(whisper_decode(context.get(), tokens.data(), static_cast<int>(tokens.size()), 0, threads) == 0,\n              "whisper_decode failed");')]:
        text = replace_once(text, call, '        std::cerr << "WHISPER_CUDA_' + phase + '_BEGIN\\n" << std::flush;\n'
                            + call + '\n        std::cerr << "WHISPER_CUDA_' + phase + '_END\\n" << std::flush;')
    return text


def cuda_session_source(text):
    require(hashlib.sha256(text.encode()).hexdigest() == SESSION_SOURCE_SHA, 'Session preimage SHA mismatch')
    text = replace_once(text, "if os.environ.get('GITHUB_ACTIONS') != 'true':", "if not Path('/kaggle/working').is_dir():")
    text = replace_once(text, 'from crispasr import Session',
                        "from crispasr import Session, set_gpu_backend\n    set_gpu_backend('cuda', lib_path=library)")
    text = replace_once(text, 'n_threads=2, use_gpu=False', 'n_threads=2, use_gpu=True, flash_attn=True')
    text = replace_once(text, '        segments = session.transcribe(pcm, language=language)',
                        "        print('WHISPER_CUDA_SESSION_BEGIN', flush=True)\n"
                        '        segments = session.transcribe(pcm, language=language)\n'
                        "        print('WHISPER_CUDA_SESSION_END', flush=True)")
    # The copied helper now lives in scratch, so bind imports to the pinned checkout explicitly.
    text = replace_once(text, "str(Path(__file__).resolve().parents[2] / 'python')",
                        "os.environ['WHISPER_PINNED_PYTHON']")
    return text


def cuda_placement(text, kind):
    """Assignments inside actual successful compute, never initialization alone."""
    require(re.search(r'use gpu\s*= 1', text) is not None, 'Runtime did not request GPU')
    require('flash attn = 1' in text and 'using CUDA0 backend' in text, 'Runtime CUDA/FA initialization absent')
    require('no GPU found' not in text, 'GPU initialization fell back to CPU')
    phases = ('ENCODE', 'DECODE') if kind == 'probe' else ('SESSION',) if kind == 'session' else ('CLI_DECODE',)
    results = {}
    for phase in phases:
        if phase == 'CLI_DECODE':
            match = re.search(r'whisper_full_with_state: strategy = \d+', text)
            require(match is not None, 'CLI actual decode boundary absent')
            section = text[match.end():]
        else:
            begin, end = 'WHISPER_CUDA_' + phase + '_BEGIN', 'WHISPER_CUDA_' + phase + '_END'
            require(text.count(begin) == text.count(end) == 1 and text.index(begin) < text.index(end),
                    'Actual compute phase markers missing or ambiguous: ' + phase)
            section = text.split(begin, 1)[1].split(end, 1)[0]
        counts = {'FLASH_ATTN': 0, 'MUL_MAT': 0}
        witnesses = []
        for line in section.splitlines():
            match = NODE.match(line)
            if not match:
                continue
            op, backend, compute = match.groups()
            op = op.strip()
            if backend == 'CUDA0' and compute == '1' and op in counts:
                counts[op] += 1
                if len(witnesses) < 6:
                    witnesses.append(line[:400])
        require(all(counts.values()), 'Actual CUDA FA/matmul compute assignment absent: ' + phase)
        results[phase] = {'cuda_compute_nodes': counts, 'bounded_assignment_witnesses': witnesses}
    return {'verified': True, 'phases': results,
            'scope': 'Critical CUDA-assigned compute inside successful inference plus accepted outputs; '
                     'not every node on GPU, not kernel timings or performance proof'}


def read_log(path):
    require(path.stat().st_size <= 64 * 1024**2, 'Diagnostic log exceeded bounded parser budget')
    return path.read_text(errors='replace')


def run_measurements(ctx):
    import struct
    repo, scratch, out, prepared = (ctx[name] for name in ('repo', 'scratch', 'out', 'prepared'))
    receipt, manifest, run, save = (ctx[name] for name in ('receipt', 'manifest', 'run', 'save'))
    sys.path.insert(0, str(repo / 'tools/ci-heavy'))
    from thewhisper_acceptance_checks import require_logits, require_transcript, AcceptanceError
    libraries = list(ctx['build'].rglob('libcrispasr.so'))
    require(len(libraries) == 1, 'Expected exactly one native shared library')
    library = libraries[0].resolve()
    cli = ctx['build'] / 'bin/crispasr'
    require(cli.is_file(), 'CLI build output missing')
    dependencies = sorted({str(p.parent.resolve()) for p in ctx['build'].rglob('*.so*') if p.is_file()})
    os.environ['LD_LIBRARY_PATH'] = ':'.join(dependencies + ['/usr/local/cuda/lib64', os.environ.get('LD_LIBRARY_PATH', '')])
    os.environ['WHISPER_PINNED_PYTHON'] = str(repo / 'python')
    probe_cpp = out / 'cuda-logit-probe.cpp'
    probe_cpp.write_text(cuda_probe_source((repo / 'tests/fixtures/thewhisper-logit-probe.cpp').read_text()))
    session_py = out / 'cuda-session.py'
    session_py.write_text(cuda_session_source((repo / 'tools/ci-heavy/thewhisper_623_session.py').read_text()))
    probe = scratch / 'cuda-logit-probe'
    run('compile-probe', ['c++', '-std=c++17', '-O2', '-I' + str(repo / 'include'),
                          '-I' + str(repo / 'ggml/include'), probe_cpp, library,
                          '-Wl,-rpath,' + str(library.parent), '-o', probe], 180)
    loaded = read_log(run('library-loader', ['ldd', library], 30))
    require('not found' not in loaded and 'ggml-cuda' in loaded, 'CUDA shared-library dependency not loaded')
    hashes = {'cli': sha(cli), 'library': sha(library), 'probe': sha(probe)}
    receipt.update(native_binary_sha256=hashes, cuda_probe_source_sha256=sha(probe_cpp),
                   cuda_session_source_sha256=sha(session_py),
                   native_dependencies_sha256={str(p.relative_to(ctx['build'])): sha(p)
                                               for p in ctx['build'].rglob('*.so*') if p.is_file()},
                   cases=[], qualification_scope='Only pinned standard TheWhisper F16, two fixtures, '
                   'one actual GPU architecture. No quantization/Elastic/Metal/Vulkan/performance acceptance.')
    require([c['name'] for c in manifest['cases']] == ['jfk', 'ko369'], 'Pinned two-case inventory mismatch')
    model = safe_path(prepared, manifest['model'])
    for case in manifest['cases']:
        name = case['name']
        result = {'name': name, 'language': case['language'], 'passed': False, 'reference_text': case['reference_text']}
        receipt['cases'].append(result)
        case_out = out / name
        case_out.mkdir()
        require({'cli': sha(cli), 'library': sha(library), 'probe': sha(probe)} == hashes, 'Native binaries changed')
        raw = case_out / 'native-logits.f32'
        save()
        log = run(name + '-logits', [probe, model, prepared / case['mel'], case['n_mels'], case['n_frames'],
                                    ','.join(map(str, case['prefill_tokens'])), raw, '2'], 900)
        text = read_log(log)
        result['logits_cuda_compute'] = cuda_placement(text, 'probe')
        metadata = [json.loads(line) for line in text.splitlines() if line.startswith('{')]
        require(len(metadata) == 1 and metadata[0]['n_vocab'] == 51866
                and metadata[0]['n_tokens'] == len(case['prefill_tokens'])
                and metadata[0]['n_mels'] == case['n_mels'] and metadata[0]['n_frames'] == case['n_frames']
                and metadata[0]['threads'] == 2, 'CUDA probe dimensions/prefill mismatch')
        ref = safe_path(prepared, case['logits'])
        require(raw.stat().st_size == ref.stat().st_size == 51866 * 4, 'Raw vector shape mismatch')
        result.update(native_logits_sha256=sha(raw), reference_logits_sha256=sha(ref))
        try:
            result['logits'] = require_logits(struct.unpack('<51866f', ref.read_bytes()),
                                              struct.unpack('<51866f', raw.read_bytes()))
        except AcceptanceError as error:
            result['logits'] = error.report
            save()
            raise
        stem = case_out / 'cli'
        log = run(name + '-cli', [cli, '--backend', 'whisper', '--gpu-backend', 'cuda', '--flash-attn',
                                 '-m', model, '-f', prepared / case['audio'], '-l', case['language'],
                                 '-nt', '-otxt', '-of', stem, '-bs', '1', '-bo', '1', '-tp', '0', '-tpi', '0', '-t', '2'], 900)
        result['cli_cuda_compute'] = cuda_placement(read_log(log), 'cli')
        result['cli_text'] = stem.with_suffix('.txt').read_text()
        try:
            result['cli_transcript'] = require_transcript(case['reference_text'], result['cli_text'])
        except AcceptanceError as error:
            result['cli_transcript'] = error.report
            save()
            raise
        session_out = case_out / 'session.json'
        log = run(name + '-session', [sys.executable, session_py, library, model,
                                     prepared / case['audio'], case['language'], session_out], 900)
        result['session_cuda_compute'] = cuda_placement(read_log(log), 'session')
        result['session'] = json.loads(session_out.read_text())
        try:
            result['session_transcript'] = require_transcript(case['reference_text'], result['session']['text'])
        except AcceptanceError as error:
            result['session_transcript'] = error.report
            save()
            raise
        result['passed'] = True
        save()
    require(len(receipt['cases']) == 2 and all(c['passed'] for c in receipt['cases']), 'Both fixtures must complete')
    receipt['model_accepted'] = True


def main():
    require(Path('/kaggle/working').is_dir() and Path('/kaggle/input').is_dir(), 'Kaggle-only worker')
    global DEADLINE
    started = time.monotonic()
    DEADLINE = started + 3600
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    out = Path('/kaggle/working') / VERSION
    scratch = Path('/kaggle/temp') / VERSION
    out.mkdir(parents=True, exist_ok=False)
    scratch.mkdir(parents=True, exist_ok=False)
    repo = scratch / 'repo'
    receipt = {'version': VERSION, 'runtime_source_commit': SOURCE, 'producer_source_commit': PRODUCER_SOURCE,
               'producer_run_id': PRODUCER_RUN, 'complete': False, 'model_accepted': False, 'commands': [],
               'script_sha256': sha(__file__), 'nominal_worker_budget_seconds': 3600,
               'budget_scope': 'Stage deadline; helper/HTTP timeouts can add latency, not a strict quota charge cap',
               'diagnostic_logging_flags': ['-DCRISPASR_DEBUG', 'GGML_SCHED_DEBUG=2'],
               'performance_proof': False}
    def save():
        temporary = out / 'receipt.json.tmp'
        temporary.write_text(json.dumps(receipt, indent=2) + '\n')
        temporary.replace(out / 'receipt.json')
    def run(label, command, timeout=1200):
        require(re.fullmatch(r'[A-Za-z0-9_.-]+', label) is not None, 'Invalid command label')
        log = out / (label + '.log')
        start = time.monotonic()
        timeout = min(timeout, max(0, DEADLINE - start))
        require(timeout > 0, 'Worker budget expired')
        receipt['active_command'] = label
        save()
        with log.open('xb') as stream:
            result = subprocess.run([str(x) for x in command], stdout=stream, stderr=subprocess.STDOUT,
                                    timeout=timeout, check=False)
        receipt['commands'].append({'label': label, 'returncode': result.returncode, 'log_sha256': sha(log),
                                    'seconds': time.monotonic() - start})
        save()
        require(result.returncode == 0, 'Command failed: ' + label)
        return log
    save()
    try:
        inherited = sorted(k for k in os.environ if k.startswith(('CRISPASR_', 'GGML_')))
        require(not inherited, 'Inherited runtime overrides invalidate CUDA control')
        os.environ.update(TMPDIR=str(scratch), HF_HOME=str(scratch / 'hf'), CUDA_VISIBLE_DEVICES='0',
                          GGML_SCHED_DEBUG='2', OMP_NUM_THREADS='2')
        for key in ('CRISPASR_ACTDUMP_OUT', 'CRISPASR_ACTDUMP_TENSOR', 'CRISPASR_IMATRIX_OUT'):
            os.environ.pop(key, None)
        receipt['admission'] = guard(scratch)
        hardware = run('hardware', ['nvidia-smi', '--id=0', '--query-gpu=name,compute_cap,driver_version,memory.total,memory.free',
                                     '--format=csv,noheader,nounits']).read_text().strip()
        fields = [part.strip() for part in hardware.split(',')]
        require(len(fields) == 5 and re.fullmatch(r'\d+\.\d+', fields[1]), 'Actual GPU compute capability unavailable')
        require(float(fields[4]) >= 4096, 'Need at least4GiB free GPU memory')
        arch = fields[1].replace('.', '')
        receipt['gpu'] = {'name': fields[0], 'compute_capability': fields[1], 'cuda_arch': arch,
                          'driver': fields[2], 'total_vram_mib': float(fields[3]),
                          'free_vram_mib': float(fields[4]), 'raw': hardware}
        save()
        nvcc = shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc'
        require(Path(nvcc).is_file(), 'Native CUDA compiler unavailable')
        nvcc_arches = run('nvcc-arches', [nvcc, '--list-gpu-arch']).read_text().split()
        require('compute_' + arch in nvcc_arches, 'Installed nvcc does not support actual GPU architecture')
        run('nvcc-version', [nvcc, '--version'])
        run('git-init', ['git', 'init', str(repo)])
        run('git-origin', ['git', '-C', str(repo), 'remote', 'add', 'origin', 'https://github.com/CrispStrobe/CrispASR.git'])
        run('git-fetch', ['git', '-C', str(repo), 'fetch', '--depth=1', 'origin', SOURCE])
        run('git-checkout', ['git', '-C', str(repo), 'checkout', '--detach', 'FETCH_HEAD'])
        require(subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip() == SOURCE,
                'Runtime checkout identity mismatch')
        run('git-submodules', ['git', '-C', str(repo), 'submodule', 'update', '--init', '--depth=1', '--',
                               'ggml', 'third_party/c2pa-audio'])
        sys.path.insert(0, str(repo / 'tools/kaggle'))
        import kaggle_harness as kh
        require(kh.detect_cuda_arch(default='') == arch, 'Harness/actual GPU architecture mismatch')
        kh.init_progress(progress_path=str(out / 'progress.jsonl'), hf_progress_repo='')
        kh.provenance(VERSION, str(repo))
        token = (kh.kaggle_token_from_dataset('gh_token.txt') or os.environ.get('GH_TOKEN')
                 or kh.kaggle_secret('GH_TOKEN'))
        require(bool(token), 'GH_TOKEN unavailable')
        receipt['pre_download_admission'] = guard(scratch)
        archive = scratch / 'producer.zip'
        receipt['artifact'] = download_artifact(token, archive)
        del token
        downloaded = scratch / 'producer'
        unpack(archive, downloaded)
        prepared = downloaded / 'prepared'
        manifest_path = prepared / 'manifest.json'
        require(sha(manifest_path) == MANIFEST_SHA, 'Pinned manifest hash mismatch')
        manifest = json.loads(manifest_path.read_text())
        complete = json.loads((prepared / 'COMPLETE.json').read_text())
        require(complete.get('manifest_sha256') == MANIFEST_SHA and complete.get('cases') == 2
                and complete.get('model_sha256') == MODEL_SHA
                and manifest.get('source_commit') == PRODUCER_SOURCE
                and manifest.get('attention_implementation') == 'eager'
                and len(manifest.get('cases', [])) == 2, 'Producer marker/source mismatch')
        for name, digest in manifest['files'].items():
            require(sha(safe_path(prepared, name)) == digest, 'Prepared file hash mismatch: ' + name)
        require(manifest.get('model_sha256') == MODEL_SHA and sha(safe_path(prepared, manifest['model'])) == MODEL_SHA,
                'Full model hash mismatch')
        for name, digest in manifest['runtime_source_sha256'].items():
            require(sha(safe_path(repo, name)) == digest, 'Runtime source hash mismatch: ' + name)
        pin = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD:ggml'], text=True).strip()
        require(pin == manifest['ggml_revision'], 'ggml revision mismatch')
        receipt.update(prepared_manifest_sha256=MANIFEST_SHA, model_sha256=MODEL_SHA,
                       runtime_source_sha256=manifest['runtime_source_sha256'], ggml_revision=pin)
        shutil.copyfile(manifest_path, out / 'prepared-manifest.json')
        archive.unlink()
        receipt['pre_build_admission'] = guard(scratch)
        kh.install_build_toolchain()
        receipt['post_toolchain_admission'] = guard(scratch)
        build = scratch / 'build'
        flags = ['cmake', '-S', str(repo), '-B', str(build), '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
                 '-DBUILD_SHARED_LIBS=ON', '-DCMAKE_CXX_FLAGS=-DCRISPASR_DEBUG', '-DGGML_NATIVE=OFF',
                 '-DGGML_METAL=OFF', '-DGGML_VULKAN=OFF', '-DGGML_BLAS=OFF',
                 '-DCRISPASR_BUILD_TESTS=OFF', '-DCRISPASR_BUILD_SERVER=OFF']
        flags += kh.cuda_build_flags(arch) + kh.cache_and_link_flags()
        receipt['configure_command'] = flags
        run('configure', flags)
        jobs = kh.safe_build_jobs(gpu=True)
        require(str(jobs) == '2', 'Expected bounded two-job CUDA build')
        build_seconds = min(2700, int(DEADLINE - time.monotonic()))
        require(build_seconds > 0, 'Worker budget expired before CUDA build')
        with kh.build_heartbeat('cuda-build'):
            kh.sh_with_progress(shlex.join(['timeout', '--signal=TERM', '--kill-after=15s', str(build_seconds),
                                           'cmake', '--build', str(build), '--target', 'crispasr-cli', 'crispasr-lib', '-j2']))
        ctx = dict(repo=repo, scratch=scratch, out=out, prepared=prepared, manifest=manifest,
                   kh=kh, receipt=receipt, run=run, save=save, build=build)
        run_measurements(ctx)
        require(receipt['model_accepted'] is True, 'Measurement hook did not establish acceptance')
        receipt['complete'] = True
    except BaseException as error:
        # Never include arbitrary networking exception text or credential-bearing URLs.
        receipt['error_type'] = type(error).__name__
        receipt['error'] = str(error) if isinstance(error, (RuntimeError, NotImplementedError)) else 'See bounded stage logs'
        raise RuntimeError('CUDA qualification did not complete; inspect retained receipt and bounded stage logs') from None
    finally:
        receipt['elapsed_seconds'] = time.monotonic() - started
        save()
        (out / 'summary.txt').write_text('complete=' + str(receipt['complete']) + '\nmodel_accepted='
                                        + str(receipt['model_accepted']) + '\n')


if __name__ == '__main__':
    main()
