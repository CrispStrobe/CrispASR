"""Sample classical internal blank disagreements for blind review."""
import hashlib
from collections import Counter


def sample(mixed, codec, baseline, trial, limit=24):
    by_id = {i: letter for letter, i in codec.IDS.items()}
    ranked = []
    transitions = Counter()
    for window, ((ids, gold, old), (other, labels, new)) in enumerate(zip(baseline, trial, strict=True)):
        if ids != other or gold != labels:
            raise ValueError('Different development rows')
        for start, end in mixed.scored_words(ids, gold):
            expected = gold[start:end]
            before, after = old[start:end], new[start:end]
            if expected != before or expected == after:
                continue
            changed = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
            if any(expected[i] or i == len(expected)-1 for i in changed):
                continue
            letters = ''.join(by_id[i] for i in ids[start:end])
            # Use coordinates for sampling. Give both readings the same chance of appearing first.
            rank = hashlib.sha256(f'arabic-word-review-v1:{window}:{start}'.encode()).hexdigest()
            choices = [before, after] if int(rank[-1], 16) % 2 == 0 else [after, before]
            readings = [''.join(letter+codec.LABELS[mark] for letter, mark in zip(letters, marks, strict=True))
                        for marks in choices]
            context = ''.join(by_id[i] + (codec.LABELS[m] if m > 0 else '') for i, m in zip(ids, gold) if i)
            transitions.update(str(after[i]) for i in changed)
            ranked.append((rank, dict(id=rank[:12], window=window, start=start,
                                      context=context, word=letters, readings=readings)))
    return dict(population=len(ranked), transitions=transitions,
                sample=[item for _, item in sorted(ranked)[:limit]])
