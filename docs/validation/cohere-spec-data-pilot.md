# Original head: candidate corpus and teacher qualification (2026-12-23)

This is the proposed first **training experiment**, not trained-head evidence.
No external draft-head weights or training archives were downloaded in this
implementation. Inspect local pins and dataset terms before invoking the
training attestation.

## Teacher provenance

Cohere Labs' official model cards declare Apache-2.0 for both
[Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
and [Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0).
Use the already registered and hash-pinned local GGUF variants in
`tools/cohere_v2_parity_manifest.json`. Store the exact original model
revision, conversion and quantization provenance, GGUF SHA256, and the
runtime token-byte fingerprint in the experiment receipt. Preserve
applicable licenses/attribution, upstream notices and the identity of
modifications; do not imply endorsement. The new head is independently
trained on the local teacher's outputs, with no imported draft checkpoint.
A checkpoint release still needs an operator review of actual teacher,
data, and derivative-model rights.

## Proposed English verbatim pilot

1. **Mini LibriSpeech** (SLR31, [source](https://openslr.org/31/), CC BY 4.0):
   two archives, `train-clean-5.tar.gz` (317.5 MiB) and
   `dev-clean-2.tar.gz` (120.2 MiB). This is a practical bounded integration
   experiment. The upstream page unexpectedly describes train-clean-5 as
   a test set; do not use filename or label as the only split proof. Inspect
   speaker identities and disjointness and do not claim held-out evaluation
   on data subsequently used for training.
2. **Full LibriSpeech** ([SLR12](https://openslr.org/12/), CC BY 4.0):
   expand to train-clean-100 (5.9 GiB, 100 hours) only after the pilot is
   useful. Keep separate speaker-disjoint development/test splits, and
   exclude all exact/near-duplicate utterances of pilot and evaluation.
3. **AMI Meeting Corpus** ([license](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml),
   CC BY 4.0): evaluate conversational-domain robustness with disjoint
   participants and meetings; initially single-speaker turns, not overlapping
   speech. This must not be used as evidence for production until actually
   measured.

Keep original corpus and attribution metadata, source archive hashes,
utterance/speaker/chapter IDs, original and converted audio digests,
conversion settings, rights evidence, and separate speaker/domain splits.
Avoid automatic acquisition and noncommercial augmentation. CC BY is a
permissive **data** license with attribution requirements; it is not the
same license as the runtime code or necessarily the resulting weights.
Never infer a commercial-release right from a string in a manifest alone.

## Pilot acceptance

Start with Nano, a bounded speaker-balanced sample and smaller hidden width;
validate actual teacher feature/ID extraction and EOS, train a small original
head, compare native/reference inference, and measure teacher-ID error and
actual verifier acceptance on separate held-out audio. Increase data and
head capacity only if useful. For each configuration retain head and
dataset hashes, training receipt, exact token/EOS and output parity, draft
computation cost, forward counts and acceptance/convergence metrics, then
measure end-to-end speculative decoding only after a real production path is
implemented. A very small CPU pilot validates the path, not target accuracy.
