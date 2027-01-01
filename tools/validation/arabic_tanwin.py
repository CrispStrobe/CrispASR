"""A matched test of a training penalty for duplicate fatḥatan before final alif."""
import copy
from collections import Counter

WEIGHT = 0.6


class Tanwin:
    def __init__(self, codec):
        self.alif = codec.IDS['ا']
        self.labels = [codec.LABELS.index(mark) for mark in ('ً', 'ًّ')]
        self.epochs = []

    def final_alif(self, ids):
        if ids.size(1) < 2:
            return ids[:, :0].bool()
        following = ids.new_zeros(ids[:, 1:].shape)
        following[:, :-1] = ids[:, 2:]
        return (ids[:, :-1] > 1) & (ids[:, 1:] == self.alif) & (following <= 1)

    def penalty(self, ids, logits):
        pairs = self.final_alif(ids)
        ending = logits.softmax(-1)[..., self.labels].sum(-1)
        return (ending[:, :-1] * ending[:, 1:] * pairs).sum() / pairs.sum().clamp_min(1)

    def counts(self, ids, gold, predictions):
        pairs = self.final_alif(ids)

        def marked(labels):
            return (labels == self.labels[0]) | (labels == self.labels[1])

        predicted = marked(predictions)
        reference = marked(gold)
        double = predicted[:, :-1] & predicted[:, 1:]
        single = predicted[:, :-1] ^ predicted[:, 1:]
        reference_single = pairs & (gold[:, :-1] >= 0) & (gold[:, 1:] >= 0)
        reference_single &= reference[:, :-1] ^ reference[:, 1:]
        return Counter(
            pairs=int(pairs.sum()),
            duplicate=int((pairs & double).sum()),
            single=int((pairs & single).sum()),
            reference_single=int(reference_single.sum()),
            reference_single_duplicate=int((reference_single & double).sum()),
            reference_single_retained=int((reference_single & single).sum()),
        )


def compare(fit, model, train, dev, classical_dev, mixed, codec, sampling, protected=False):
    import torch

    # Both arms start with the same weights and consume the same random draws.
    rng = torch.get_rng_state()
    results = {}
    arms = [('combined', WEIGHT)] if protected else [('control', 0.0), ('penalty', WEIGHT)]
    for arm, weight in arms:
        torch.set_rng_state(rng)
        copies = copy.deepcopy(sampling)
        audit = Tanwin(codec)
        protection = dict(threshold=0.8, epochs=[]) if protected else None
        history = fit(copy.deepcopy(model), train, dev, mixed, classical_dev, copies,
                      protection=protection, epochs=1, tanwin=audit, tanwin_weight=weight)
        results[arm] = dict(weight=weight, history=history, sampling=copies, tanwin=audit.epochs,
                            selected=mixed.choose(history))
        if protected:
            results[arm]['protection'] = protection
    return results
