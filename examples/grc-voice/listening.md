# Blinded Greek listening study

This is a private evaluation tool for the desktop CFVOICE1 voice. A coordinator
prepares the packet. Each listener opens `review.html` in a browser, chooses
a reading convention, plays the clips, rates intelligibility and pronunciation
fit, and exports one JSON file. No network upload occurs. Keep
`coordinator.json` and all measurement files away from listeners until
ballots have been returned. Use a fresh output folder for every new packet.
Do not place any recording, ballot or voice weight in Git.

## What listeners hear

Every prompt has two randomized renderings from the same model. The first
condition is the current reader waveform. The other condition scales the
raw C++ samples down to a peak of one when necessary, before clipping.
This is a listening experiment only. No reader behavior has changed.
Where the raw signal already fits, these conditions are identical and
serve as a consistency check. Both the prompts and the order within
each prompt are shuffled independently. The content digest ties the
ballot to the local answer key. It does not authenticate a listener.

- **Classical Attic.** Three articles have an additional spoken reference
  recorded by Yokocentaur. [ταῖς](https://commons.wikimedia.org/wiki/File:Ταῖς_Attic.ogg),
  [ἡ](https://commons.wikimedia.org/wiki/File:Ἡ_Attic.ogg) and
  [τὰ](https://commons.wikimedia.org/wiki/File:Τὰ_Attic.ogg) are individual
  modern reconstructions by one speaker. Their resampled, level-adjusted
  recordings retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- **Ancient phrases.** Eight prompts compare synthesis conditions only.
  Listeners choose reconstructed Attic, Koine, Erasmian, Modern Greek or
  no preference. The scorer separates the selected conventions. Each convention is a criterion for evaluating the same voice. There is no matching
  human reference for these phrases.
- **Contemporary Greek.** The same [four FLEURS controls](quality.md) as the
  ASR trial include human readings. Recordings and sentences from
  [Google FLEURS](https://huggingface.co/datasets/google/fleurs) by Conneau
  et al. retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

All 37 clips are presented as mono 16 kHz PCM. Playback RMS targets −23 dBFS
with at most 12 dB gain and a peak cap of 0.98. This does not equalize
perceived loudness or hide clear differences between speakers. The model
weights from Ampixa Labs are [CC BY-NC 4.0](README.md#model-preparation).
Keep the local comparison noncommercial. The packet discloses sources
without identifying the order.

## Reproduce on a disposable Linux CPU worker

Use the voice conversion in [README.md](README.md#model-preparation).
Use the same pinned upstream `sanotts/pypkg`, NumPy, SciPy and SoundFile
as [the readback run](quality.md#reproduction). Whisper is unnecessary.
Run these commands from the repository root.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/../sanotts/pypkg"
c++ -std=c++17 -O2 -fPIC -shared -Isrc -Iexamples/grc-voice src/mms_grc.cpp -o libgrc.so
c++ -std=c++17 -O2 examples/grc-voice/voice.cpp -o grc-probe
python examples/grc-voice/fetch_controls.py
python examples/grc-voice/listen.py ../packet --fetch-attic
python examples/grc-voice/context_energy.py > ../packet/context.json
python -m unittest discover -s examples/grc-voice -p 'test_listening.py'
```

The Attic download is explicit. Subsequent runs reuse the three files in
`controls/` after digest checks. The upstream implementation calculates
the reference tensors first. Then `grc-probe` dumps durations, mel features,
decoder controls and raw PCM in a temporary directory. The comparison
transposes upstream channel-major mel features before testing frame-major
output. Exact token durations, maximum absolute mel error ≤ 0.0001,
waveform correlation ≥ 0.999 and exact equality between the clamped probe
and the desktop C API are prerequisites for this packet.

On a machine with Python Playwright and an existing Chromium installation,
set `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH` to that executable and run
`python examples/grc-voice/check_review.py ../packet/review.html`.
The check plays one clip, simulates the remaining form interactions and
intercepts the save action. It never writes a ballot.

Collect the reviews privately and run the scorer with the matching key.
Omit the last argument to see the no-review state.

```sh
python examples/grc-voice/score_listening.py ../packet/coordinator.json ../ballots/*.json
```

The score separates speaker roles and pronunciation conventions.
Intelligibility includes all listeners. Pronunciation fit excludes
“cannot assess” and is counted only where listeners reported relevant
experience. Self-report is unverified. The scorer rejects duplicate codes,
mismatched packets and missing ratings. It intentionally reports blocked
release status and returns 1. No number of self-reported votes grants
release approval. A coordinator must independently assess listener
expertise, human references, consistency, the failed ASR check and the
candidate's own untested readback.

## Measurements from 2 January 2027

Colab CPU session `folio-grc-listen`, CrispASR source `1caeecc83`,
diagnostic code `39e5a970b`. [Measurements by prompt](listening-20270102.json).
All 15 token-duration sequences matched. Maximum absolute differences
were 0.00000668 for mel, 0.0601 for controls and 0.0215 for raw PCM.
Minimum clamped waveform correlation was 0.999988. The nominal reader
reached the clamp on 2,644 of 451,072 ancient phrase samples and
6,119 of 444,928 contemporary samples. Listeners have not established
whether scaling before clipping sounds better.

[Context probe](context-20270102.json) using the common token timing,
256 samples per frame, excluding boundary IDs. The energy calculation uses a model-predicted window. Its boundaries have not been independently aligned to phonemes.

| Initial article | Isolated RMS, dBFS | In context | Context RMS, dBFS |
|---|---:|---|---:|
| ταῖς | −20.9 | ταῖς πόλεσιν | −14.7 |
| ἡ | −66.5 | ἡ θάλασσα | −51.6 |
| τὰ | −49.2 | τὰ βιβλία | −34.0 |

The original runtime and port differed by less than 0.001 dB on each
of these six measurements. Isolated ἡ and τὰ were unusually quiet even
before clipping. Avoid treating the three short articles as evidence
of voice-wide pronunciation accuracy. The context probe cannot show that
the vowels are intelligible. No listener ballots were collected in this run.
The browser smoke test exercised real playback and simulated form events
without submitting a review.
