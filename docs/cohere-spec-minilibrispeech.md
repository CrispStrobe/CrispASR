# Mini LibriSpeech local pilot

Start with the exact Mini LibriSpeech train-clean-5 and dev-clean-2 archives
from [OpenSLR SLR31](https://openslr.org/31/), explicitly licensed CC BY 4.0.
OpenSLR lists the two archives at roughly 317.5 and 120.2 MiB. The upstream
[Kaldi Mini LibriSpeech recipe](https://github.com/kaldi-asr/kaldi/blob/master/egs/mini_librispeech/s5/run.sh)
uses the former to train and the latter for development evaluation. Do not
assume the split names are proof of speaker separation: the preparation tool
checks every numeric reader identity in both unpacked directories before
applying caps. Real read-speech quality and out-of-domain acceptance remain
unmeasured until extraction, training and paired evaluation.

The official [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
and [2B](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) cards both
state Apache-2.0. Preserve the exact model revision and license text,
applicable notices, and any quantization/conversion modification notices.
See [Apache-2.0 terms](https://www.apache.org/licenses/LICENSE-2.0) and the
[CC BY 4.0 deed](https://creativecommons.org/licenses/by/4.0/) for attribution,
license links and modification records. These licenses are permissive, but
this is not a determination that every recording or eventual distilled
artifact is cleared for every jurisdiction; review the rights and any
privacy/publicity obligations before training or distributing the head.

Manually obtain and verify source archives, preserve their SHA256 digests and
any upstream checksum/README/license information, then unpack into separate
local directories. The script does not perform downloads, archive extraction,
or independent archive verification: it records the operator-attested digests
of those original archives, plus independently computed source-FLAC and
converted-WAV hashes. Use a written rights/provenance attestation reflecting
the actual review and retain attribution; an arbitrary nonempty string is not
a rights grant. Local input and output are kept out of the repository.

```sh
python3 tools/prepare_cohere_minilibrispeech.py \
  --train-dir /data/LibriSpeech/train-clean-5 \
  --val-dir /data/LibriSpeech/dev-clean-2 \
  --train-archive-sha256 "$TRAIN_ARCHIVE_SHA256" \
  --val-archive-sha256 "$DEV_ARCHIVE_SHA256" \
  --teacher-sha256 "$TEACHER_SHA256" \
  --rights-attestation 'Reviewed and retained archive source, CC BY 4.0 terms, attribution and rights evidence (review reference)' \
  --ffmpeg /usr/bin/ffmpeg --output local-private-mini \
  --max-train 2000 --max-val 500

python3 tools/cohere_spec_extract.py extract \
  --lib /path/to/libcrispasr.so --teacher /path/to/teacher.gguf \
  --teacher-sha256 "$TEACHER_SHA256" --manifest local-private-mini/audio.json \
  --output local-private-corpus --threads 4 --device cpu
```

The first command validates regular numeric speaker/chapter/utterance paths,
rejects shared speakers and repeated digests, selects in deterministic
speaker-round-robin order up to each **attempt** cap, and converts FLAC using
an explicit local ffmpeg. Every conversion must produce mono 16 kHz PCM16;
empty or over-35-second clips are excluded explicitly, not truncated to a
training clip. The emitted manifest includes source split/reader/chapter IDs,
source and WAV hashes, attribution, rights declaration and conversion notes.
Hard errors cannot produce `audio.json`; inspect `incomplete.json` if present.
It is compatible with the extractor described in [cohere-spec-corpus.md](cohere-spec-corpus.md).

## Independent test split

To reserve an untouched read-speech test set, obtain and review the separate
[LibriSpeech test-clean archive (SLR12)](https://openslr.org/12/) under CC BY 4.0.
Add these options to the preparation command above:

```sh
--test-dir /data/LibriSpeech/test-clean \
--test-archive-sha256 "$TEST_ARCHIVE_SHA256" --max-test 100
```

All three unpacked trees must have mutually disjoint speakers and different
archive hashes, even for readers outside the selected caps. The same
rights-attestation and source retention requirements apply to the additional
archive. The extractor retains the `test` partition in its feature manifest
and pins the original audio manifest. The trainer checks its integrity but
does not use its examples for gradient updates or epoch selection. After
selecting the final checkpoint with validation, follow the
[separate evaluation protocol](cohere-spec-draft-training.md#independent-test-evaluation).
Do not tune hyperparameters or repeatedly select checkpoints on test metrics.

## Larger training corpus and learning curves

Every held-out utterance in the first pilot contained tokens absent from its
compact training vocabulary. `--corpus librispeech-100` replaces the two Mini
LibriSpeech trees with [LibriSpeech](https://openslr.org/12/) train-clean-100
(251 readers) and dev-clean. Mini LibriSpeech is a subset of LibriSpeech, so
do not combine the two corpora. Verify the archives against the publisher's
`md5sum.txt` before computing the SHA-256 pins.

Reserve test readers that no earlier run has used. `--exclude-test-speakers`
takes a comma-separated list and fails if a listed reader is absent. The
first pilot used readers 61, 121, 237, 260, 672 and 908.

```sh
python3 tools/prepare_cohere_minilibrispeech.py --corpus librispeech-100 \
  --train-dir /data/LibriSpeech/train-clean-100 \
  --val-dir /data/LibriSpeech/dev-clean \
  --test-dir /data/LibriSpeech/test-clean \
  --train-archive-sha256 "$TRAIN_ARCHIVE_SHA256" \
  --val-archive-sha256 "$DEV_ARCHIVE_SHA256" \
  --test-archive-sha256 "$TEST_ARCHIVE_SHA256" \
  --exclude-test-speakers 61,121,237,260,672,908 \
  --teacher-sha256 "$TEACHER_SHA256" --rights-attestation "$RIGHTS_REVIEW" \
  --ffmpeg /usr/bin/ffmpeg --output local-private-100 \
  --max-train 4000 --max-val 80 --max-test 68
```

Extract the teacher features once, then cut nested training subsets. Each
subset keeps all validation and test rows and records its parent digest.
Train one head per manifest and compare them on validation only.

```sh
python3 tools/cohere_spec_subset.py --manifest local-private-corpus/manifest.json \
  --train 128 500 1500
```

Keep untouched
LibriSpeech test sets and an out-of-domain holdout, e.g. separately licensed
meeting speech [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) (CC BY 4.0) or
owner-consented conversational audio. Separate all recording/speaker groups,
including alternate cuts, across splits. [Mozilla Common Voice](https://common-voice.github.io/common-voice-docs/en/datasets/)
is a possible CC0 English variation source; review the exact version and access
conditions (including the no-reidentification rule). Do not use VoxPopuli's
noncommercial code/checkpoints merely because its speech data is CC0.

Fixture tests use short synthetic FLACs made by an installed ffmpeg, not a
model or downloaded content:

```sh
python3 -m unittest discover -s tests -p test_prepare_cohere_minilibrispeech.py
```
