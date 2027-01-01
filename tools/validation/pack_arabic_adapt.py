"""Pack the offline Arabic prose experiment for Kaggle script mode."""
import argparse
import hashlib
import re
from pathlib import Path


def pack(codec, candidate=None, engine=None, scoring=None, mixed=False, balanced=False, diagnose=False, protect=False, review=False, tanwin=False, tanwin_protected=False):
    tanwin = tanwin or tanwin_protected
    diagnose = diagnose or review or tanwin
    if diagnose and protect:
        raise ValueError("Choose either baseline diagnostics or protected training")
    balanced = balanced or diagnose or protect
    mixed = mixed or balanced
    root = Path(__file__).resolve().parent
    if hashlib.sha256(codec).hexdigest() != '0833ca12dd393186b704f5b11f93393e8868ebc4596634f79bd68889dc6ac313':
        raise ValueError('Expected the pinned CrispEmbed arabic_text.py')
    # The in-memory module has no __file__. Only the codec functions are used.
    text = codec.decode().replace('Path(__file__)', 'Path("arabic_text.py")')
    worker = (root / 'arabic_second_opinion_kaggle.py').read_text(encoding='utf-8')
    for key, name in [('CONTRACT_TEXT', 'arabic_second_opinion_remote.py'), ('READER_TEXT', 'arabic_reader_cases.py')]:
        worker = worker.replace(key+' = None', key+' = '+repr((root/name).read_text(encoding='utf-8')))
    if candidate is None and not mixed:
        source = (root / 'arabic_adapt.py').read_text(encoding='utf-8')
    else:
        if not mixed and not re.fullmatch('[0-9a-f]{64}', candidate):
            raise ValueError('Expected the SHA-256 of the trained GGUF')
        if hashlib.sha256(engine).hexdigest() != '9b69e515b8dc7cc8614da88589f813c8ee8f8bae840f9ec6035ac2cdc2877933':
            raise ValueError('Expected the pinned engine.py')
        if hashlib.sha256(scoring).hexdigest() != '67108c06f98a8a69cb4fb4c09885191d550a295cb7e88a2e4871df8d8dac8c0b':
            raise ValueError('Expected the pinned eval_arabic.py')
        compare = scoring[scoring.index(b'def compare('):scoring.index(b'def run(')]
        source = (root / 'arabic_classical.py').read_text(encoding='utf-8')
        for key, value in [('CANDIDATE', candidate), ('ENGINE', engine.decode()), ('COMPARE', compare.decode())]:
            source = source.replace(key+' = None', key+' = '+repr(value), 1)
        if mixed:
            if candidate is not None:
                raise ValueError('Mixed training starts from the original pilot')
            classical = source.replace('TEXT = None', 'TEXT = '+repr(text))
            source = (root / 'arabic_adapt.py').read_text(encoding='utf-8')
            if tanwin_protected:
                source = source.replace('TANWIN_PROTECTED = False', 'TANWIN_PROTECTED = True', 1)
            if tanwin:
                source = source.replace('TANWIN = None',
                                        'TANWIN = '+repr((root/'arabic_tanwin.py').read_text()), 1)
            if review:
                source = source.replace('WORD_REVIEW = None',
                                        'WORD_REVIEW = '+repr((root/'arabic_word_review.py').read_text()), 1)
            if protect:
                source = source.replace('PROTECT = False', 'PROTECT = True', 1)
            if diagnose:
                source = source.replace('DIAGNOSE = False', 'DIAGNOSE = True', 1)
            if balanced:
                source = source.replace('BALANCED = False', 'BALANCED = True', 1)
            source = source.replace('MIXED = None', 'MIXED = '+repr((root/'arabic_mixed.py').read_text()))
            source = source.replace('CLASSICAL = None', 'CLASSICAL = '+repr(classical))
    code = source.replace('TEXT = None', 'TEXT = '+repr(text)).replace('WORKER = None', 'WORKER = '+repr(worker), 1)
    compile(code, 'arabic-prose.py', 'exec')
    return code.encode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('codec', type=Path)
    parser.add_argument('output', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--tanwin-protected', action='store_true', help='Combine the penalty with internal blank protection')
    mode.add_argument('--tanwin', action='store_true', help='Compare a duplicate tanwin penalty after one matched epoch')
    mode.add_argument('--word-review', action='store_true', help='Sample classical word disagreements at epoch one')
    mode.add_argument('--protect', action='store_true', help='Retain confident internal pilot blanks in modern training')
    mode.add_argument('--diagnose', action='store_true', help='Replay balanced training for development diagnostics only')
    mode.add_argument('--balanced', action='store_true', help='Mix equal counts per batch at the original budget')
    mode.add_argument('--classical', metavar='GGUF_SHA256', help='Pack the paired classical evaluation instead')
    mode.add_argument('--mixed', action='store_true', help='Train with classical replay and evaluate both domains')
    args = parser.parse_args()
    train = args.codec.parent
    native = args.classical or args.mixed or args.balanced or args.diagnose or args.protect or args.word_review or args.tanwin or args.tanwin_protected
    payload = pack(args.codec.read_bytes(), args.classical,
                   (train.parent/'engine.py').read_bytes() if native else None,
                   (train/'eval_arabic.py').read_bytes() if native else None, mixed=args.mixed, balanced=args.balanced,
                   diagnose=args.diagnose, protect=args.protect, review=args.word_review, tanwin=args.tanwin,
                   tanwin_protected=args.tanwin_protected)
    with args.output.open('xb') as output:
        output.write(payload)
    print(hashlib.sha256(payload).hexdigest())
