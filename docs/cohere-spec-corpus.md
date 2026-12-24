# Local teacher corpus for the independent draft head

This extractor creates pseudo-labels from the exact Cohere v2 GGUF and the
native greedy decoder, not from a third-party CTC checkpoint. It taps the
post-final-RMSNorm encoder output `[T, D]` **once** and decodes that same output
with an English/verbatim prompt. It does not fetch models or audio, infer
commercial clearance, or provide a general-purpose transcript dataset.

## Prepare a licensed local corpus

Confirm that the teacher's license permits this use and that the audio and
any incorporated works can be used to train and distribute a commercial head.
Curate clips (mono 16 kHz PCM16 WAV, at most 35 seconds each) with speaker or
recording groups kept in one split. Exact source-file and decoded-PCM hashes
are enforced across the corpus, but they cannot detect alternate encodings,
near duplicates, overlaps in recordings, or unknown speaker identity. Group
metadata supports the curator's split decisions; it is not speaker detection.

Each manifest entry must state explicit source/provenance and rights evidence;
`CC0-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0`, `BSD-2-Clause`,
`BSD-3-Clause`, `LicenseRef-Public-Domain`,
`LicenseRef-Commercial-Clearance`, and `LicenseRef-Owner-Commercial` are the
supported declarations. Use LicenseRef values only with a documented grant or
public-domain basis. Preserve attribution obligations. No NC, SA, unknown
licenses, or undocumented external checkpoint. The tool checks the declarations,
not their truth. Do not copy restricted/private data into public repository
archives, logs, or CI artifacts merely because the files contain numeric labels.

Example `audio.json` (replace all placeholder strings and hashes; add at least
one clearly separated train and held-out validation clip):

```json
{
  "schema_version": 1,
  "teacher_sha256": "<64 lowercase hex digits>",
  "samples": [
    {
      "id": "speaker-a-001",
      "split": "train",
      "group": "speaker-a",
      "path": "clips/a.wav",
      "audio_sha256": "<64 lowercase hex digits>",
      "license": "LicenseRef-Owner-Commercial",
      "source": "Original recording reference and recording date",
      "rights": "Documented training and commercial-distribution grant; internal grant reference",
      "language": "en",
      "mode": "verbatim"
    },
    {
      "id": "speaker-b-001",
      "split": "val",
      "group": "speaker-b",
      "path": "clips/b.wav",
      "audio_sha256": "<64 lowercase hex digits>",
      "license": "LicenseRef-Owner-Commercial",
      "source": "Separate original recording reference and date",
      "rights": "Documented training and commercial-distribution grant; internal grant reference",
      "language": "en",
      "mode": "verbatim"
    }
  ]
}
```

Paths must be relative to and contained by the manifest directory; `group` is
optional for two-way manifests and cannot appear in multiple splits. If a third
`test` split is supplied, all rows must declare a speaker/recording group. On Linux/macOS, with
NumPy and a current shared build exposing the Cohere v2 stage APIs:

```sh
python3 tools/cohere_spec_extract.py identity \
  --lib /path/to/libcrispasr.so --teacher /path/to/teacher.gguf \
  --teacher-sha256 "$TEACHER_SHA256" > identity.json

python3 tools/cohere_spec_extract.py extract \
  --lib /path/to/libcrispasr.so --teacher /path/to/teacher.gguf \
  --teacher-sha256 "$TEACHER_SHA256" --manifest audio.json \
  --output local-private-corpus --threads 4 --device cpu
```

The `identity` command does not need audio or run inference. It returns the
teacher and complete ordered vocabulary fingerprints, input dimension, vocabulary
size, reserved/non-draft token IDs, tap and observed-backend information. The
optional input-manifest `tokenizer_sha256` can pin that exact vocabulary too.
`--device metal|cuda|vulkan` requests a GPU explicitly and errors rather than
accepting silently observed CPU fallback. A 512-token default generation limit
can be overridden with `--max-new-tokens` (up to 1024). The runtime model's own
limit may be lower. Inherited Cohere draft/oracle/tuning environment settings are
cleared; this is a single-clip scalar greedy stage, not the chunked transcript
retry policy or a throughput benchmark.

The fresh output directory contains per-clip `.npz` files (`features` float32
`[T,D]`, `target_ids` int32 `[L]`) and `manifest.json` for the trainer. The
manifest records hashes of the teacher, shared library, tokenizer, source WAV,
and feature file, together with the original audio manifest SHA256, declared
rights, split and actual backend.
The decoder API excludes prompt and EOS; the extractor additionally checks each
returned ID against the corresponding native logit argmax and verifies the final
EOS logit, and rejects reserved IDs. Clips with no observed EOS, empty targets,
forbidden targets, or insufficient CTC frames (target length plus adjacent
repeats exceeds `2*T`) are explicitly listed in `excluded`. If the remaining
clips do not retain every requested split, or any native or pin validation fails
mid-extraction, only `incomplete.json` is created, never a usable trainer
manifest. No labels are rewritten to rescue unsuitable clips.

Synthetic fake-C-ABI tests run without any model or downloads:

```sh
python3 -m unittest discover -s tests -p test_cohere_spec_extract.py
```

These tests check the stage layout, embedded-NUL tokenizer bytes, exact target
IDs/EOS, license/provenance/pin/split gates and fail-closed output behavior;
they do not establish real-corpus quality, acceptance rate, or speedup.
