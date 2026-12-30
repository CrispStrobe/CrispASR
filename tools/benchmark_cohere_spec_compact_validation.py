#!/usr/bin/env python3
"""Model-free CPU component A/B for compact Cohere CTC validation.

Run on a quiet host with NumPy and PyTorch. Reports log-probability tensor
sizes, not peak memory. Excludes model forward, training and native decoding.
"""

import json
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F

import cohere_spec_draft as draft


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261230)
    for vocab, frames, nactive in ((32000, 320, 2048), (65536, 448, 4096), (65536, 480, 8192),
                                    (16384, 320, 2048)):
        if vocab == 16384:  # standalone Nano-shaped repeat with the same seed
            rng = np.random.default_rng(20261230)
        rows = np.append(np.sort(rng.choice(vocab, nactive, replace=False)), vocab)
        inverse = np.full(vocab, -1, dtype=np.int64)
        inverse[rows[:-1]] = np.arange(nactive)
        compact = draft.CompactVocabulary(rows, inverse)
        active = torch.from_numpy(rows)
        x = torch.from_numpy(rng.normal(size=(frames, len(rows))).astype(np.float32))
        targets = rng.choice(rows[:-1], size=60).astype(np.int64)
        targets[::7] = rng.choice(np.flatnonzero(inverse < 0), size=len(targets[::7]))

        def dense():
            full = x.new_full((frames, vocab + 1), -draft.MAX_ABS_VALUE)
            full[:, active] = x
            lp = F.log_softmax(full, dim=-1)
            loss = F.ctc_loss(lp.unsqueeze(1), torch.from_numpy(targets),
                              [frames], [len(targets)], blank=vocab)
            return loss.item(), full.argmax(-1)

        def sparse():
            lp, mapped, greedy = draft.compact_validation(x, targets, compact, active)
            loss = F.ctc_loss(lp.unsqueeze(1), torch.from_numpy(mapped),
                              [frames], [len(targets)], blank=lp.shape[-1] - 1)
            return loss.item(), greedy

        times = [[], []]
        errors = []
        for i in range(12):  # 2 warmup pairs, then 10 alternating measured pairs
            values = {}
            order = ((0, dense), (1, sparse)) if i % 2 == 0 else ((1, sparse), (0, dense))
            for k, fn in order:
                start = time.perf_counter()
                values[k] = fn()
                elapsed = time.perf_counter() - start
                if i >= 2:
                    times[k].append(elapsed)
            if not torch.equal(values[0][1], values[1][1]):
                raise RuntimeError("compact validation argmax differs")
            np.testing.assert_allclose(values[0][0], values[1][0], atol=2e-4, rtol=2e-6)
            errors.append(abs(values[0][0] - values[1][0]))
        unseen = len(np.unique(targets[inverse[targets] < 0]))
        res = dict(vocabulary=vocab, frames=frames, active_with_blank=len(rows),
                   unseen_classes=unseen, measured_pairs=10, greedy_match=True,
                   max_abs_ctc_loss_difference=max(errors),
                   dense_median_ms=1000 * statistics.median(times[0]),
                   sparse_median_ms=1000 * statistics.median(times[1]),
                   dense_logprob_bytes=4 * frames * (vocab + 1),
                   sparse_logprob_bytes=4 * frames * (len(rows) + unseen))
        res["ratio"] = res["dense_median_ms"] / res["sparse_median_ms"]
        print(json.dumps(res, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
