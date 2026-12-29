"""Measure a fixed prose continuation against the original withheld Thaqalayn volumes."""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import types

WORKER = None
TEXT = None
ENGINE = None
COMPARE = None
CANDIDATE = None
VOLUMES = {
    'uyun-akhbar-al-rida-vol-1.csv': ('3eb69eb7d986bb425bbec8bc4237acf4434e3f764f898146a4f21f2e209f73bc', 72517),
    'uyun-akhbar-al-rida-vol-2.csv': ('7a0ed2f8df4104a35e0c5f8af902c8306b53d1552b347c6904e4d392a87df867', 73689),
}


def reports(raw, codec, taken):
    for _, text in csv.reader(io.StringIO(raw.decode('utf-8-sig'))):
        row = list(codec.words(text))
        plain = ' '.join(word for word, _ in row)
        if plain and plain not in taken:
            taken.add(plain)
            yield plain, row


def paired(gold, pilot, trial):
    counts = Counter(fixes=0, regressions=0)
    for (word, labels), (a, old), (b, new) in zip(gold, pilot, trial, strict=True):
        if word != a or word != b:
            raise ValueError('Different base letters')
        if min(labels) >= 0 and max(labels) > 0:
            counts['fixes'] += old != labels and new == labels
            counts['regressions'] += old == labels and new != labels
    return counts


def main():
    worker = types.ModuleType('worker')
    exec(WORKER, worker.__dict__)
    mount, out, cli = worker.build_native()
    trial, = Path('/kaggle/input').rglob('arabic-prose-trial.gguf')
    worker.require(hashlib.sha256(trial.read_bytes()).hexdigest() == CANDIDATE, 'Unexpected trial weights')
    evaluate(worker, mount, out, cli, trial, trial.parent)


def evaluate(worker, mount, out, cli, trial, folder):
    codec = worker.load('codec', TEXT)
    engine = worker.load('engine', ENGINE)
    compare = worker.load('score', COMPARE).compare
    library, = cli.parent.rglob('libcrispembed-diacritizer.so')
    report = dict(pilot=worker.EXPECTED['arabic-q8_0.gguf'], trial=hashlib.sha256(trial.read_bytes()).hexdigest(), works={})
    taken = set()
    models = {}
    try:
        for name, path in [('pilot', mount/'arabic-q8_0.gguf'), ('trial', trial)]:
            models[name] = engine.Diacritizer(str(library), str(path))
        for filename, (digest, expected_words) in VOLUMES.items():
            raw = (folder/filename).read_bytes()
            worker.require(hashlib.sha256(raw).hexdigest() == digest, 'Edition changed')
            scores = {name: Counter() for name in models}
            changes = Counter()
            for plain, row in reports(raw, codec, taken):
                outputs = {k: list(codec.words(model.restore(plain))) for k, model in models.items()}
                for key, output in outputs.items():
                    compare(row, output, scores[key])
                changes.update(paired(row, outputs['pilot'], outputs['trial']))
            worker.require(all(s['words'] == expected_words for s in scores.values()), 'Wrong sample size')
            worker.require(scores['trial']['exact'] - scores['pilot']['exact'] ==
                           changes['fixes'] - changes['regressions'], 'Inconsistent paired totals')
            report['works'][filename] = dict(scores, **changes, sha256=digest)
            print(filename, scores, changes, flush=True)
    finally:
        for model in models.values():
            model.close()
    (out/'classical.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
