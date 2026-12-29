"""Classical replay for the private Arabic CPU continuation."""
import csv
import hashlib
import io
import random

CONTROL = {
    'nahj-al-balagha.csv': '5ab6eace4f79fd72a499777b869ccb5273793e0861ceb8e8a1b3d667ccece6b1',
    'sifat-al-shia.csv': '8b5599e8d226ccb9d528bc318ccd81895c0f5336ad79102422ea1e23154c82bb',
    'test.csv': '091e880635a4331909ed94a1dede6f65056d6c10aa7e793db318299c02f84fcd',
}
DEV = 'al-kafi-vol-1-book-3.csv'
TRAIN = 'al-kafi.csv'
SOURCES = {**CONTROL, DEV: '893a8f63befd78ee8002677c4b837153159beae7db00d766edd482caaef5ffe4',
           TRAIN: '2dc4f5ae2b362af8c93ec03a4302c5b707c20534b5926f84d6c0d2cc82fd4af6'}


def rows(folder, name, digest, codec):
    raw = (folder/name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(name)
    for _, text in csv.reader(io.StringIO(raw.decode('utf-8-sig'))):
        row = list(codec.words(text))
        if row:
            yield row


def windows(row, limit):
    chunk, size = [], 0
    for word, labels in row:
        if len(word) > limit:
            raise ValueError('Oversized token')
        if size + len(word) > limit:
            yield chunk
            chunk, size = [], 0
        chunk.append((word, labels))
        size += len(word) + 1
    if chunk:
        yield chunk


def sample(chunk, codec):
    text = ' '.join(word for word, _ in chunk)
    targets = []
    for _, marks in chunk:
        if targets:
            targets.append(-100)
        # Match the pilot supervision, including blank slots in marked words.
        targets.extend(marks if max(marks) > 0 else [-100]*len(marks))
    return text, [codec.IDS[c] for c in text], targets


def reserve(folder, codec, reserved, volumes):
    for name, digest in {**CONTROL, **{k: v[0] for k, v in volumes.items()}}.items():
        for row in rows(folder, name, digest, codec):
            reserved.update(codec.keys(row))


def prepare(folder, codec, reserved):
    sets = {}
    for name in (DEV, TRAIN):
        seen, used, samples = set(), set(), []
        for row in rows(folder, name, SOURCES[name], codec):
            keys = codec.keys(row)
            if keys & reserved:
                continue
            if name == TRAIN and sum(max(m) > 0 for _, m in row) < .85 * len(row):
                continue
            used.update(keys)
            for chunk in windows(row, codec.WINDOW):
                item = sample(chunk, codec)
                if item[0] in seen or max(item[2]) <= 0 or codec.keys(chunk) & reserved:
                    continue
                samples.append(item)
                seen.add(item[0])
                used.update(codec.keys(chunk))
        if not samples:
            raise ValueError('No samples in '+name)
        sets[name] = samples
        reserved.update(used)
    random.Random(291229).shuffle(sets[TRAIN])
    return sets[TRAIN][:1800], sets[DEV]


def scored_words(ids, labels):
    start = 0
    for end, token in enumerate([*ids, 0]):
        if token > 1:
            continue
        gold = labels[start:end]
        if gold and min(gold) >= 0 and max(gold) > 0:
            yield start, end
        if not token:
            break
        start = end + 1


def exact(ids, labels, guesses):
    hits = total = 0
    for start, end in scored_words(ids, labels):
        hits += labels[start:end] == guesses[start:end]
        total += 1
    return hits, total


def choose(history):
    """Maximize equal-weight development accuracy with neither domain below pilot."""
    first = history[0]
    def gain(row):
        m, c = row['modern'] - first['modern'], row['classical'] - first['classical']
        if min(m, c) < 0:
            return -1
        return m * first['words'] + c * first['marks']
    return max(range(len(history)), key=lambda i: gain(history[i]))


def balanced_order(order, modern, counts):
    """Use a shuffled order to break ties among the least-used examples."""
    if len(order) % 2 or not 0 < modern < len(order) or len(counts) != len(order):
        raise ValueError('Expected two nonempty pools and an even training budget')
    result = [None] * len(order)
    for side in (0, 1):
        pool = sorted((i for i in order if (i >= modern) == side), key=counts.__getitem__)
        for slot in range(len(order)//2):
            index = pool[slot % len(pool)]
            result[2*slot+side] = index
            counts[index] += 1
    return result


def diagnose(baseline, trial):
    """Count disjoint word outcomes and aligned label errors against epoch zero."""
    from collections import Counter
    outcomes = Counter()
    groups = {direction: Counter() for direction in ('fix', 'loss')}
    positions = {}
    transitions = {}
    for (ids, gold, old), (seq, labels, new) in zip(baseline, trial, strict=True):
        if ids != seq or gold != labels or len({len(ids), len(gold), len(old), len(new)}) != 1:
            raise ValueError('Unaligned development rows')
        for a, b in scored_words(ids, gold):
            before, after = old[a:b] == gold[a:b], new[a:b] == gold[a:b]
            outcome = ('kept' if after else 'loss') if before else ('fix' if after else 'miss')
            outcomes[outcome] += 1
            changed = set()
            for i in range(a, b):
                kind = ('final' if i == b-1 else 'internal') + ('_mark' if gold[i] else '_blank')
                tally = positions.setdefault(kind, Counter())
                tally['total'] += 1
                tally['pilot'] += old[i] == gold[i]
                tally['trial'] += new[i] == gold[i]
                if (old[i] == gold[i]) == (new[i] == gold[i]):
                    continue
                changed.add(kind)
                direction = 'fix' if new[i] == gold[i] else 'loss'
                wrong = old[i] if direction == 'fix' else new[i]
                key = f'{kind}:{gold[i]}:{wrong}'
                counts = transitions.setdefault(key, Counter())
                counts[direction] += 1
                if outcome == direction:
                    counts['word_'+direction] += 1
            if outcome in groups:
                groups[outcome]['+'.join(sorted(changed))] += 1
    return dict(words=outcomes, groups=groups, positions=positions, transitions=transitions)


def protected_slots(ids, targets, blank_probs, threshold):
    """Only supplied modern labels strictly inside a word are eligible."""
    if len(ids) != len(targets) or len(ids) != len(blank_probs):
        raise ValueError('Unaligned teacher predictions')
    return [i for i in range(len(ids)-1) if ids[i] > 1 and ids[i+1] > 1
            and targets[i] > 0 and blank_probs[i] >= threshold]
