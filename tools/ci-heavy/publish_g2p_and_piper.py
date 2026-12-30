#!/usr/bin/env python3
"""Make espeak_de_more.tsv and four Piper voices again and publish them (cstr/g2p-dicts, cstr/piper-voices-GGUF).

The dictionary lacks everything after "winternd" (HISTORY, 2026-12-28). The published files of the four voices came from
an old converter: three lost weights or speakers and cannot speak, en_GB-cori had the settings of another voice. Every
file is made from pinned sources and goes out only if it is byte for byte the one that was read back before.

    python tools/ci-heavy/publish_g2p_and_piper.py              # make and compare only
    python tools/ci-heavy/publish_g2p_and_piper.py --publish    # needs HF_TOKEN; pip: see PIP
"""
import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIP = 'piper-tts==1.9.2 gguf==0.19.0 numpy==2.2.6 onnx==1.24.0 huggingface_hub'
DICTIONARIES = 'cstr/g2p-dicts'
MORE = ('espeak_de_more.tsv', 'efdf897fb6a1175445c551d09cbcac42228d8302179b5c744a4ea64fdb919708')
VOICES = 'cstr/piper-voices-GGUF'
UPSTREAM = ('rhasspy/piper-voices', '21413ff6fd1e18dd66ab111ba5f0b111d8a7f55c')
FILES = {
    'de/de_DE/mls/medium/de_DE-mls-medium': '0e93cef771a0330de3d87cf1ce209787af498c35ec8e5960d0dc30e78c825112',
    'de/de_DE/thorsten_emotional/medium/de_DE-thorsten_emotional-medium':
        'cefdb20c93c8e3f64abbd38200dc3b7683d66d1cc8440e5329e787b90463aafc',
    'en/en_US/libritts_r/medium/en_US-libritts_r-medium':
        '7827fc7e24105d314d8a094d19a5993d665c51d989c0f570d14aa5d45375e2c8',
    'en/en_GB/cori/medium/en_GB-cori-medium': 'aa66b20f43f2107ae646a89d5e98c2fe995230799a4487af32ea62223fc4f0c7',
}
# As in the files before: speech of these voices says that it is synthetic (docs/eu-ai-act.md).
EVIDENCE = ('rhasspy/piper single-speaker VITS; every voice is one named donor. de_DE-eva_k and de_DE-karlsson are '
            'HUI-Audio-Corpus-German narrators (librivox-derived); de_DE-thorsten is Thorsten Mueller (ThorstenVoice, CC0).')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    scratch = Path(os.environ.get('HEAVY_SCRATCH') or tempfile.mkdtemp())
    made = []  # repository, its type, file, sha256

    old = hf_hub_download(DICTIONARIES, 'espeak_de.tsv', repo_type='dataset', local_dir=scratch)
    words = hf_hub_download(DICTIONARIES, 'olaph_de.txt', repo_type='dataset', local_dir=scratch)
    more = scratch / MORE[0]
    with open(more, 'wb') as f:
        subprocess.run([sys.executable, ROOT / 'tools/gen-g2p-dictionary.py', '--voice', 'de', '--have', old, '--words',
                        words], stdout=f, check=True)
    made.append((DICTIONARIES, 'dataset', more, MORE[1]))

    for name, expected in FILES.items():
        onnx = hf_hub_download(UPSTREAM[0], name + '.onnx', revision=UPSTREAM[1], local_dir=scratch)
        hf_hub_download(UPSTREAM[0], name + '.onnx.json', revision=UPSTREAM[1], local_dir=scratch)
        target = scratch / ('piper-%s-f16.gguf' % name.rsplit('/', 1)[1])
        subprocess.run([sys.executable, ROOT / 'models/convert-piper-to-gguf.py', '--onnx', onnx, '--output', target,
                        '--speaker-identity', 'real_person', '--speaker-identity-evidence', EVIDENCE], check=True)
        made.append((VOICES, 'model', target, expected))

    lines = ['| file | sha256 | as tested |', '|---|---|---|']
    lines += ['| %s | %s | %s |' % (f.name, sha256(f)[:16], sha256(f) == expected) for _, _, f, expected in made]
    print('\n'.join(lines), flush=True)
    if any(sha256(f) != expected for _, _, f, expected in made):
        sys.exit('a file is not the tested one; nothing was published')
    if args.publish:
        api = HfApi(token=os.environ['HF_TOKEN'])
        for repo, kind, message in ((DICTIONARIES, 'dataset', 'German: the words that espeak_de.tsv lacks'),
                                    (VOICES, 'model', 'Four voices converted again: all weights, speakers and settings')):
            mine = [(f, expected) for r, _, f, expected in made if r == repo]
            commit = api.create_commit(repo, repo_type=kind, commit_message=message, operations=[
                CommitOperationAdd(path_in_repo=f.name, path_or_fileobj=str(f)) for f, _ in mine])
            for f, expected in mine:  # as everybody gets it
                got = hf_hub_download(repo, f.name, repo_type=kind, revision=commit.oid, token=False,
                                      local_dir=scratch / 'back')
                if sha256(got) != expected:
                    sys.exit('%s came back different' % f.name)
            lines += ['', 'Published and read back: %s, commit %s' % (repo, commit.oid)]
            print(lines[-1], flush=True)
    if os.environ.get('HEAVY_OUT'):
        Path(os.environ['HEAVY_OUT'], 'summary.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
