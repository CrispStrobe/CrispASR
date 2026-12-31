"""Private Kaggle CPU research run. Adapt the pinned Q8 pilot to publisher prose."""
import hashlib
import json
import os
from pathlib import Path
import struct
import unicodedata

WORKER = None
MIXED = None
BALANCED = False
DIAGNOSE = False
WORD_REVIEW = None
TANWIN = None
TANWIN_PROTECTED = False
PROTECT = False
CLASSICAL = None
TEXT = None
BOOKS = {
    '60835807': 'ceb4333e9d36f6c37411c992232dfaa192e4eebc94060a94d9bc0186f1107abe',
    '47360402': '7c818524a9b7bcd1eaed43922eea1b5a4beb2d3f49c4498d8a9e0066e638ec72',
    '72647050': '88a47187444a865ee099a26d8b9578e149f2d601165cbdaabc922e176d15a4ef',
    '18528352': 'a0326c38ba07c5fb91dc1938349b1dabbc48fd4744d5a03fa5f0aac2f1e1a5c6',
    '48246418': 'c40cc852c69360e25cba8dd3845ea61b7de3c5ca4d68fc47ad045499e9d26127',
    '83091497': '706c5ac258369473a6e1e3a545e97e378ebc40ac4eb77786e25586145953c7e7',
}
PILOT = '9f4d5564611149d8f062fb1580c5e6bda22ef7e105ae34f1e5c9408c1c4b73ae'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def layout(data):
    # This is deliberately limited to one byte-verified model, not a GGUF parser.
    if sha(data) != PILOT:
        raise ValueError('Wrong Q8 pilot')
    pos = data.index(b'embed.weight') - 8
    for _ in range(17):
        size, = struct.unpack_from('<Q', data, pos)
        pos += 8
        name = data[pos:pos + size].decode()
        pos += size
        rank, = struct.unpack_from('<I', data, pos)
        pos += 4
        *dims, kind, offset = struct.unpack_from('<' + 'Q'*rank + 'IQ', data, pos)
        pos += 8*rank + 12
        if kind not in (0, 8):
            raise ValueError('Unexpected tensor type')
        yield name, tuple(reversed(dims)), kind, 2560 + offset


def unpack(data):
    import numpy as np
    import torch

    tensors = {}
    for name, shape, kind, pos in layout(data):
        n = int(np.prod(shape))
        if kind == 8:
            blocks = np.frombuffer(data, 'i1', n // 32 * 34, pos).reshape(-1, 34)
            scales = blocks[:, :2].copy().view('<f2').astype('f')
            value = blocks[:, 2:] * scales
        else:
            value = np.frombuffer(data, '<f4', n, pos).copy()
        tensors[name] = torch.from_numpy(value.reshape(shape))
    return tensors


def network(data):
    import torch
    from torch import nn
    weights = unpack(data)

    class Pilot(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding.from_pretrained(weights['embed.weight'], freeze=False)
            self.layers = nn.ModuleList(nn.LSTM(192, 192, batch_first=True, bidirectional=True) for _ in range(2))
            self.dense = nn.Linear(192, 192)
            self.head = nn.Linear(192, 15)
            self.drop = nn.Dropout(.10)
            for name, param in self.matrices().items():
                param.data.copy_(weights[name])

        def matrices(self):
            params = {'embed.weight': self.embed.weight, 'dense.weight': self.dense.weight,
                      'dense.bias': self.dense.bias, 'head.marks.weight': self.head.weight,
                      'head.marks.bias': self.head.bias}
            for i, layer in enumerate(self.layers):
                for direction, suffix in [('fwd', ''), ('bwd', '_reverse')]:
                    prefix = f'rnn.{i}.{direction}.'
                    params[prefix+'wx'] = getattr(layer, 'weight_ih_l0'+suffix)
                    params[prefix+'wh'] = getattr(layer, 'weight_hh_l0'+suffix).T
                    params[prefix+'bx'] = getattr(layer, 'bias_ih_l0'+suffix)
                    getattr(layer, 'bias_hh_l0'+suffix).requires_grad_(False).zero_()
            return params

        def forward(self, ids):
            x = self.embed(ids)
            for layer in self.layers:
                y = layer(self.drop(x))[0]
                x = y[:, :, :192] + y[:, :, 192:]
            return self.head(self.dense(self.drop(x)))

    return Pilot()


def export(data, model):
    import numpy as np
    out = bytearray(data)
    params = model.matrices()
    digest = hashlib.sha256()
    for name, shape, kind, pos in layout(data):
        array = params[name].detach().numpy().copy()
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(name)
        digest.update(array.tobytes())
        if kind == 8:
            x = array.reshape(-1, 32)
            scale = np.abs(x).max(axis=1, keepdims=True) / 127
            q = np.rint(x / np.where(scale == 0, 1, scale)).clip(-127, 127).astype('i1')
            array = np.concatenate((scale.astype('<f2').view('i1'), q), axis=1)
        out[pos:pos+array.nbytes] = array.tobytes()
    for old, new in [(b'Crisp Arabic prose pilot', b'Crisp Arabic prose trial'),
                     (b'971d5b04477e9593151d536d3e6f90c3255cc2eba89fe030890dbc4e080c78f2', digest.hexdigest().encode())]:
        if len(old) != len(new) or out.count(old) != 1:
            raise ValueError('Unexpected metadata')
        out = out.replace(old, new)
    return bytes(out)


def contexts(text, codec, reserved, used):
    for line in text.splitlines():
        row = list(codec.words(unicodedata.normalize('NFC', line).replace('ـ', '')))
        if not row or codec.keys(row) & reserved:
            continue
        used.update(codec.keys(row))
        chunk = []
        size = 0
        for word, labels in row:
            if len(word) > codec.WINDOW:
                raise ValueError('Oversized token')
            if size + len(word) > codec.WINDOW:
                yield chunk
                chunk, size = [], 0
            chunk.append((word, labels))
            size += len(word) + 1
        if chunk:
            yield chunk


def sample(chunk, codec):
    sentence = ' '.join(word for word, _ in chunk)
    labels = []
    for _, marks in chunk:
        if labels:
            labels.append(-100)
        labels.extend(-100 if m in (0, codec.LABELS.index('ّ')) else m for m in marks)
    return sentence, [codec.IDS[c] for c in sentence], labels


def fit(model, train, dev, mixed=None, classical_dev=None, sampling=None, diagnostic=None, protection=None, review=None,
        *, epochs=4, tanwin=None, tanwin_weight=0.0):
    import copy
    import torch
    from torch.nn import functional as F
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00035)

    counts = [0] * len(train)

    def batches(rows, training):
        order = torch.randperm(len(rows)).tolist() if training else list(range(len(rows)))
        if training and sampling is not None:
            boundary = sampling['modern_pool']
            order = mixed.balanced_order(order, boundary, counts)
            if protection is not None and any((i >= boundary) != (j % 2) for j, i in enumerate(order)):
                raise ValueError('Expected interleaved modern and classical contexts')
            sampling['epochs'].append(dict(modern=sum(i < boundary for i in order),
                                           classical=sum(i >= boundary for i in order),
                                           modern_range=[min(counts[:boundary]), max(counts[:boundary])],
                                           classical_range=[min(counts[boundary:]), max(counts[boundary:])]))
        for start in range(0, len(rows), 48):
            batch = [rows[i] for i in order[start:start+48]]
            width = max(len(x) for _, x, _ in batch)
            yield (torch.tensor([x+[0]*(width-len(x)) for _, x, _ in batch]),
                   torch.tensor([y+[-100]*(width-len(y)) for _, _, y in batch]))

    history = []
    best = None
    for epoch in range(epochs + 1):
        if epoch:
            model.train()
            if protection is not None:
                exposure = dict(supplied=0, protected=0)
                protection['epochs'].append(exposure)
            for x, y in batches(train, True):
                optimizer.zero_grad()
                logits = model(x)
                prior = teacher(x).softmax(-1)
                if protection is not None:
                    # Balanced batches alternate modern and classical, starting with modern.
                    exposure['supplied'] += int((y[::2] > 0).sum())
                    for i in range(0, len(x), 2):
                        slots = mixed.protected_slots(x[i].tolist(), y[i].tolist(), prior[i, :, 0].tolist(),
                                                      protection['threshold'])
                        if slots:
                            y[i, slots] = -100
                            exposure['protected'] += len(slots)
                ce = F.cross_entropy(logits.transpose(1, 2), y)
                # Retain pilot behavior on unsupervised Arabic positions.
                unknown = (y == -100) & (x > 1)
                kl = F.kl_div(logits.log_softmax(-1), prior, reduction='none').sum(-1)
                loss = ce + 0.6 * (kl * unknown).sum() / unknown.sum().clamp_min(1)
                if tanwin_weight:
                    loss = loss + tanwin_weight * tanwin.penalty(x, logits)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
        model.eval()
        with torch.no_grad():
            hits = sum(int((model(x).argmax(-1) == y).sum()) for x, y in batches(dev, False))
            if mixed:
                correct = total = 0
                panel = []
                if tanwin is not None:
                    from collections import Counter
                    tally = Counter()
                for x, y in batches(classical_dev, False):
                    predictions = model(x).argmax(-1)
                    if tanwin is not None:
                        tally.update(tanwin.counts(x, y, predictions))
                    for seq, gold, pred in zip(x.tolist(), y.tolist(), predictions.tolist(), strict=True):
                        good, count = mixed.exact(seq, gold, pred)
                        if diagnostic is not None:
                            panel.append((seq, gold, pred))
                        correct += good
                        total += count
                if tanwin is not None:
                    tanwin.epochs.append(dict(tally))
                if diagnostic is not None:
                    if epoch == 0:
                        baseline = panel
                    else:
                        diagnostic.append(mixed.diagnose(baseline, panel))
                        if review:
                            review(baseline, panel)
                if not total:
                    raise ValueError('Empty classical development panel')
                hits = dict(modern=hits, marks=sum(v >= 0 for _, _, ys in dev for v in ys),
                            classical=correct, words=total)
        history.append(hits)
        index = mixed.choose(history) if mixed else history.index(max(history))
        if index == epoch:
            best = copy.deepcopy(model.state_dict())
        print('dev', epoch, hits, flush=True)
    model.load_state_dict(best)
    return history


def main():
    import types
    worker = types.ModuleType('worker')
    exec(WORKER, worker.__dict__)
    if DIAGNOSE:
        mount, out = worker.verified_inputs()
    else:
        mount, out, cli = worker.build_native()
    codec = worker.load('codec', TEXT)
    reader = worker.load('reader', worker.READER_TEXT)
    contract = worker.load('contract', worker.CONTRACT_TEXT)
    import torch
    torch.manual_seed(291229)
    torch.set_num_threads(2)
    root, = Path('/kaggle/input').rglob('60835807.txt')
    pilot = mount / 'arabic-q8_0.gguf'
    data = pilot.read_bytes()
    model = network(data)
    speech = (mount / 'nahw.jsonl').read_bytes()
    groups = reader.speech_groups(speech)
    reserved = set()
    for sentence in groups:
        reserved.update(codec.keys(list(codec.words(sentence))))
    mixed = classical_dev = None
    if MIXED:
        mixed = worker.load('mixed', MIXED)
        classical = worker.load('classical', CLASSICAL)
    sets = {}
    for book in reversed(BOOKS):
        if mixed and len(sets) == 2:
            mixed.reserve(root.parent, codec, reserved, classical.VOLUMES)
        raw = root.with_name(book+'.txt').read_bytes()
        worker.require(sha(raw) == BOOKS[book], book)
        rows, used, seen = [], set(), set()
        for chunk in contexts(raw.decode('utf-8-sig'), codec, reserved, used):
            item = sample(chunk, codec)
            if item[0] in seen or max(item[2]) < 0:
                continue
            rows.append(item)
            seen.add(item[0])
            used.update(codec.keys(chunk))
        reserved.update(used)
        sets[book] = rows
    test, dev, *parts = sets.values()
    train = sum(parts, [])
    report = {'books': BOOKS, 'pilot_sha256': PILOT, 'torch': torch.__version__, 'inputs': worker.EXPECTED,
              'rows': {k: len(v) for k,v in sets.items()}, 'dev_total': sum(y >= 0 for _,_,ys in dev for y in ys)}

    def predict(path, text):
        value = contract.read_words(cli, path, text)['text']
        worker.require(reader.bare(value) == text, 'Base drift')
        return value

    def parity(path):
        hits = total = 0
        with torch.no_grad():
            for text, ids, _ in dev[:12]:
                got = list(codec.words(predict(path, text)))
                ref = iter(model(torch.tensor([ids])).argmax(-1)[0].tolist())
                expected = [next(ref) for _ in ids]
                wanted = [v for i,v in zip(ids, expected, strict=True) if i > 1]
                native = [m for _, marks in got for m in marks]
                hits += sum(a == b for a,b in zip(wanted, native, strict=True))
                total += len(wanted)
        print('native decisions', hits, total, flush=True)
        worker.require(total and hits / total >= .98, 'PyTorch/native disagreement')
        return [hits, total]

    model.eval()
    if not DIAGNOSE:
        report['before'] = parity(pilot)
    if mixed:
        replay, classical_dev = mixed.prepare(root.parent, codec, reserved)
        train.extend(replay)
        report['replay'] = dict(train=len(replay), dev=len(classical_dev), sources=mixed.SOURCES)
    if BALANCED:
        report['sampling'] = dict(modern_pool=len(train)-len(replay), epochs=[])
    if TANWIN:
        audit = worker.load('tanwin', TANWIN)
        report['comparison'] = audit.compare(fit, model, train, dev, classical_dev, mixed, codec,
                                             report.pop('sampling'), protected=TANWIN_PROTECTED)
        (out/'tanwin.json').write_text(json.dumps(report, indent=2)+'\n')
        return
    if PROTECT:
        report['protection'] = dict(threshold=0.8, epochs=[])
    if DIAGNOSE or PROTECT:
        report['changes'] = []
        report['labels'] = codec.LABELS
    review = None
    if WORD_REVIEW:
        sampler = worker.load('review', WORD_REVIEW)

        def review(baseline, trial):
            report['word_review'] = sampler.sample(mixed, codec, baseline, trial)

    report['history'] = fit(model, train, dev, mixed, classical_dev, report.get('sampling'),
                            report.get('changes'), report.get('protection'), review, epochs=1 if review else 4)
    selected = mixed.choose(report['history']) if mixed else report['history'].index(max(report['history']))
    report['selected'] = selected
    if DIAGNOSE:
        (out/'diagnostic.json').write_text(json.dumps(report, indent=2)+'\n')
        return
    candidate = out / ('arabic-mixed-trial.gguf' if mixed else 'arabic-prose-trial.gguf')
    candidate.write_bytes(export(data, model) if selected else data)
    report['candidate'] = sha(candidate.read_bytes())
    report['after'] = parity(candidate)
    import shutil
    shutil.copyfile(root.with_name('credits.txt'), out / 'credits.txt')
    from collections import Counter
    for label, path in [('pilot', pilot), ('trial', candidate), ('ichkil', mount/'ichkil-q8_0.gguf')]:
        counts = Counter()
        for text, _, labels in test:
            output = list(codec.words(predict(path, text)))
            for (word, expected), (actual, got) in zip(codec.words(text), output, strict=True):
                worker.require(word == actual, 'Word alignment')
                gold = labels[:len(word)]
                labels = labels[len(word)+1:]
                for i,(y,p) in enumerate(zip(gold,got,strict=True)):
                    if y < 0:
                        continue
                    key = 'final' if i == len(word)-1 else 'internal'
                    counts[key+'_total'] += 1
                    counts[key+'_hit'] += y == p
        report['crane_'+label] = dict(counts)
        print(label, counts, flush=True)
    for panel, rows in reader.speech_panels(speech).items():
        counts = Counter()
        for ref, text, gold in rows:
            values = {k: predict(p, text) for k,p in [('pilot', pilot), ('trial', candidate)]}
            aligned = [reader.words(r['transcription']) for r in groups[text]]
            for label, value in values.items():
                for scope, score in reader.scores(text, value, gold).items():
                    counts[label+'_'+scope] += score['hit']
                    if label == 'pilot':
                        counts[scope+'_total'] += score['total']
                for word, readings in zip(reader.words(value), zip(*aligned, strict=True), strict=True):
                    if len(set(readings)) == 1 and reader.MARKS.search(readings[0]):
                        counts[label+'_exact'] += word == readings[0]
                        counts['exact_total'] += label == 'pilot'
        report[panel] = dict(counts)
    (out/'adapt.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report, flush=True)
    if mixed and selected:
        classical.evaluate(worker, mount, out, cli, candidate, root.parent)


if __name__ == '__main__':
    main()
