"""Kaggle CPU check of the CrispEmbed diacritizer dispatch and real model marks."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import types


# Keep the Git tarballs opaque during upload. Kaggle expands .tar.gz files.
EXPECTED = {
    'arabic-q8_0.gguf': '9f4d5564611149d8f062fb1580c5e6bda22ef7e105ae34f1e5c9408c1c4b73ae',
    'embed-candidate.bin': '41f0385c2c835da8dd2f7288b6286a969279ef296fef2953ed9c288b9d30d4c4',
    'ggml-cpu-source.bin': 'c5ebbbe4c1771d4adeec2cb012e6a34df7de75121bfe0420634fef229c98d169',
    'ichkil-q8_0.gguf': '58512cdcb82777174786fee001cf03a6c81e527369ae2a4328e32a01070f19fd',
    'nahw.jsonl': 'eb03d8c4be104aa807205b25083b1e06c9e71c2c01ca6ca523439fd07737f0bb',
    'qatr.csv': 'f1c7e92d22b7acc3d2711c501311c29c7d152db76768041b0b9c4d573d7f0d3f',
}
SOURCE = 'ab59f40cc0e70d8100cea07c18d3c5cf1e30d556'
GGML = '1954f130d2ba20a40cd026b321edb61603b67906'
READER_TEXT = None
CONTRACT_TEXT = None
FOLLOWUP = False

# Thin entry point for the standalone library. The source-owned parser,
# inference, selector and JSON code compile directly from the pinned input.
DISPATCH = r'''
#include "diacritize_cli.h"
#include "core/env_gate.h"
#include <cstring>

int main(int argc, char **argv) {
    diacritize_cli::options options;
    std::vector<std::string> input;
    std::string file;
    int threads = 1;
    bool json = false;
    for (int i = 1; i < argc; ++i) {
        if (diacritize_cli::parse(argc, argv, i, options)) continue;
        if (!std::strcmp(argv[i], "--json")) json = true;
        else if (!std::strcmp(argv[i], "-t") && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (!std::strcmp(argv[i], "-f") && i + 1 < argc) file = argv[++i];
        else if (argv[i][0] != '-') input.emplace_back(argv[i]);
        else return 2;
    }
    if (options.second_opinion) {
        if (options.second_opinion->empty() || options.model.empty() || !json) {
            std::fputs("second-opinion requires a local GGUF, --diacritize MODEL and --json\n", stderr);
            return 1;
        }
        if (!core_env::on("CRISPEMBED_DIACRITIZER_SECOND_OPINION")) {
            std::fputs("second-opinion gate is disabled\n", stderr);
            return 1;
        }
    }
    return diacritize_cli::run(options, input, file, threads, json);
}
'''


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(name, code):
    module = types.ModuleType(name)
    exec(compile(code, name, 'exec'), module.__dict__)
    return module


def command(*args, timeout=600):
    print('+', *(str(arg) for arg in args), flush=True)
    subprocess.run(args, check=True, timeout=timeout)


def extract(archive, target, revision):
    with tarfile.open(archive, 'r:gz') as package:
        require(package.pax_headers.get('comment') == revision, 'Wrong Git archive revision')
        package.extractall(target, filter='data')


def verified_inputs():
    root = Path('/kaggle/input')
    output = Path('/kaggle/working')
    require(root.is_dir() and output.is_dir() and os.environ.get('KAGGLE_KERNEL_RUN_TYPE'),
            'This job runs on Kaggle CPU')
    markers = list(root.rglob('embed-candidate.bin'))
    require(len(markers) == 1, 'Expected one pinned Arabic validation dataset')
    mount = markers[0].parent
    for name, expected in EXPECTED.items():
        with (mount / name).open('rb') as stream:
            require(hashlib.file_digest(stream, 'sha256').hexdigest() == expected, f'Input mismatch: {name}')
    print(json.dumps({'source': SOURCE, 'ggml': GGML, 'inputs': EXPECTED, 'load': os.getloadavg()}), flush=True)
    mem = Path('/proc/meminfo').read_text()
    available = int(next(line.split()[1] for line in mem.splitlines() if line.startswith('MemAvailable:')))
    require(available >= 3 * 1024**2, 'The remote worker needs 3 GiB available memory')
    return mount, output


def build_native():
    mount, output = verified_inputs()
    work = Path('/kaggle/temp/crisp-arabic-reader')
    source = work / 'source'
    source.mkdir(parents=True, exist_ok=False)
    extract(mount / 'embed-candidate.bin', source, SOURCE)
    extract(mount / 'ggml-cpu-source.bin', source / 'ggml', GGML)
    standalone = source / 'tools/diacritics'
    (standalone / 'reader_dispatch.cpp').write_text(DISPATCH)
    with (standalone / 'CMakeLists.txt').open('a') as buildfile:
        buildfile.write('''
add_executable(reader-cli reader_dispatch.cpp "${CRISPEMBED_ROOT}/examples/cli/diacritize_cli.cpp")
target_include_directories(reader-cli PRIVATE "${CRISPEMBED_ROOT}/examples/cli")
target_link_libraries(reader-cli PRIVATE crispembed-diacritizer)
''')
    require(shutil.which('cmake') and shutil.which('c++'), 'Kaggle CPU image lacks the offline C++ toolchain')
    build = work / 'build'
    command('cmake', '-S', standalone, '-B', build, '-DCMAKE_BUILD_TYPE=Release', '-DGGML_NATIVE=OFF',
            '-DGGML_BLAS=OFF', '-DGGML_CUDA=OFF', '-DGGML_METAL=OFF', '-DGGML_VULKAN=OFF',
            '-DGGML_BUILD_TESTS=OFF', '-DGGML_BUILD_EXAMPLES=OFF')
    command('cmake', '--build', build, '--parallel', '2', '--target', 'reader-cli', 'test-diacritizer')
    command(build / 'test-diacritizer', timeout=60)
    cli = build / 'reader-cli'
    return mount, output, cli


def run():
    mount, output, cli = build_native()
    baseline = mount / 'ichkil-q8_0.gguf'
    secondary = mount / 'arabic-q8_0.gguf'
    contract = load('native_contract', CONTRACT_TEXT)
    reader = load('reader_cases', READER_TEXT)
    speech = (mount / 'nahw.jsonl').read_bytes()
    panels = reader.speech_panels(speech)
    groups = reader.speech_groups(speech)
    probes = [] if FOLLOWUP else contract.operators(cli, baseline, secondary)
    controls = []
    passages = {} if FOLLOWUP else reader.qatr_passages((mount / 'qatr.csv').read_bytes())
    for ref, text in passages.items():
        one, two, marked, _ = contract.compare_readings(cli, baseline, secondary, text)
        protection = reader.protection_control(ref, text, {'ichkil': one['text'], 'tashkeel': two['text']})
        offered = reader.offered_readings(text, marked)
        controls.append({'ref': ref, **protection, 'suggestions': len(offered), 'offered': offered})
    pilot = panels.pop('pilot')
    domains = panels if FOLLOWUP else {'grammar_fixture': reader.grammar_cases(), 'speech_agreement': pilot}
    comparison = {}
    for domain, cases in domains.items():
        results = []
        for ref, text, gold in cases:
            one, two, marked, _ = contract.compare_readings(cli, baseline, secondary, text)
            preview = reader.suggestion_preview(one, marked)
            offered = reader.offered_readings(text, marked, gold)
            effect, changes = reader.suggestion_effect(text, one['text'], preview, gold)
            methods = {'ichkil': one['text'], 'tashkeel': two['text'], 'suggestions_preview': preview}
            extra = {'exact': reader.exact_speech_words(groups[text], methods)} if FOLLOWUP else {}
            results.append({'ref': ref, 'suggestions': len(offered), 'offered': offered,
                            'scores': {name: reader.scores(text, value, gold) for name, value in methods.items()},
                            'suggestion_effect': effect, 'scored_mark_changes': changes, **extra})
        comparison[domain] = results
    receipt = {'source': SOURCE, 'ggml': GGML, 'inputs': EXPECTED, 'probes': probes, 'qatr': controls,
               'comparison': comparison, 'scope': 'Standalone native dispatch and real models. Full CLI and Folio are separate.'}
    if FOLLOWUP:
        receipt['excluded_pilot'] = [ref for ref, _, _ in pilot]
    (output / 'arabic-reader-native.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print({name: len(rows) for name, rows in comparison.items()}, flush=True)


if __name__ == '__main__':
    run()
