"""Pack the offline Arabic prose experiment for Kaggle script mode."""
import argparse
import hashlib
from pathlib import Path


def pack(codec):
    root = Path(__file__).resolve().parent
    if hashlib.sha256(codec).hexdigest() != '0833ca12dd393186b704f5b11f93393e8868ebc4596634f79bd68889dc6ac313':
        raise ValueError('Expected the pinned CrispEmbed arabic_text.py')
    # The in-memory module has no __file__. Only the codec functions are used.
    text = codec.decode().replace('Path(__file__)', 'Path("arabic_text.py")')
    worker = (root / 'arabic_second_opinion_kaggle.py').read_text(encoding='utf-8')
    for key, name in [('CONTRACT_TEXT', 'arabic_second_opinion_remote.py'), ('READER_TEXT', 'arabic_reader_cases.py')]:
        worker = worker.replace(key+' = None', key+' = '+repr((root/name).read_text(encoding='utf-8')))
    source = (root / 'arabic_adapt.py').read_text(encoding='utf-8')
    code = source.replace('TEXT = None', 'TEXT = '+repr(text)).replace('WORKER = None', 'WORKER = '+repr(worker))
    compile(code, 'arabic-prose.py', 'exec')
    return code.encode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('codec', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    payload = pack(args.codec.read_bytes())
    with args.output.open('xb') as output:
        output.write(payload)
    print(hashlib.sha256(payload).hexdigest())
