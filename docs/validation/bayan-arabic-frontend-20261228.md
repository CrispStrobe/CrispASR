# Arabic vowels and Tiny‑Voca reference check

Ichkil is the first vowel model to try for a CrispASR Tiny‑Voca backend. The current CrispEmbed diacritizer can feed Bayan's existing Arabic phonemizer, and the resulting tokens already run through the pinned speech graph. Keep an option for text with editor-supplied vowels. Contextual ambiguity and spoken endings still need their own checks.

## What the projects provide

- **CrispEmbed** has an existing GGUF diacritizer with a C API and CLI. Ichkil is its preferred Arabic model. Crisp Tashkeel is the smaller experimental BiLSTM trained on selected classical works. The engine can preserve whole partially marked words and report candidate readings for doubtful words. Its reported certainty needs calibration on the intended domain. [CrispEmbed guide](https://github.com/CrispStrobe/CrispEmbed/blob/7ecf0e26f30a5676e80e1c01bc057865cb117a0e/docs/diacritics.md) · [Crisp Tashkeel evaluation](https://github.com/CrispStrobe/CrispEmbed/blob/7ecf0e26f30a5676e80e1c01bc057865cb117a0e/docs/validation/nlp/vowels/README.md)
- **crisp-diacritics** provides a Prose font that suggests glyphs and an export that writes actual Unicode marks. Its optional browser neural comparison uses the CrispEmbed engine. Crisp Arud scans already vowelled verse. The contextual CLI is a separate, opt-in line of work for prose endings and name chains. Its speech study found 1,073/1,133 internal positions and 199/274 final positions recovered by its retained CLI. Agreed marks at prompt endings were scarce, and a text boundary alone cannot establish an audible pause. Fatḥatan can also appear on either of two positions for the same reading. [Crisp Diacritics](https://github.com/CrispStrobe/crisp-diacritics/tree/eca51fee066d65bfac9ac5b975b65e78211ffba4) · [Speech study](https://github.com/CrispStrobe/crisp-diacritics/blob/eca51fee066d65bfac9ac5b975b65e78211ffba4/experiments/arabic-context/speech.md)
- **Bayan** plans a reading using CATT, Rawi and optional Qwen context, then converts the marked text into Tiny‑Voca phonemes and stress. Its speech wrapper applies voice-specific adjustments at synthesis time. The 4.5M-parameter voice model includes waveform generation and offers eight fixed MSA voices. [Bayan model inventory](https://github.com/Amawawdeh/bayan-arabic-tts/blob/d97a3640e05f588f6c92aed44385b9d02e76864a/docs/MODELS.md) · [Speech wrapper](https://github.com/Amawawdeh/bayan-arabic-tts/blob/d97a3640e05f588f6c92aed44385b9d02e76864a/bayan/speech.py) · [Tiny‑Voca Arabic](https://huggingface.co/oddadmix/tiny-voca-arabic-v2.1/tree/4f367b2eaa60e9c6670cbd808b931d793bbcc983)

## Actual practice-set result

Ran the published crisp-diacritics WebAssembly engine under Node 24.22.1 with each Q8_0 file in turn. Bayan's practice export at `d97a3640e05f588f6c92aed44385b9d02e76864a` has fingerprint `389521ccc0ebb698`. Each reader received the 12 Market lines together and each half of a meaning pair independently. All 78 lines preserved base text, punctuation and whitespace. The scorer rejected zero lines for either reader. Both readers also preserved the exact supplied marks in the partial-input control `قَال محمد، عَلَم وعلم.`

| Reader | Exact Market word readings | Internal / ending-only misses | Both sides right | Individual targets right |
|---|---:|---:|---:|---:|
| Ichkil Q8_0 | 90/97 | 5 / 2 | 10/33 | 41/66 |
| Crisp Tashkeel Q8_0 | 58/97 | 31 / 8 | 0/33 | 22/66 |
| Bayan saved CATT-EO | 87/97 | 6 / 4 | — | — |
| Bayan saved specialist vote | 92/97 | 3 / 2 | — | — |
| Bayan saved final readings | 93/97 | 3 / 1 | — | — |

Bayan's saved Market predictions were rescored with the same `score_line` function. Its paired practice predictions were outside the saved Market data. This is a published practice set with a provisional answer key. Treat the results as evidence for which integration to try first. In particular, Ichkil and Bayan both picked Oman where the key intended Amman in the first Market line. See the [separate comparison](#font-and-unicode-export-comparison) for the font and Unicode exporter. [Bayan scoring protocol](https://github.com/Amawawdeh/bayan-arabic-tts/blob/d97a3640e05f588f6c92aed44385b9d02e76864a/bench/fair/README.md)

## Actual synthesis smoke check

Fed Ichkil's `market:0` prediction through the upstream `PM2.write` path with ONNX Runtime 1.24.4 and `CPUExecutionProvider`. The mono 24 kHz PCM16 result has 107,609 samples including wrapper padding, with peak magnitude 15,651. The check demonstrates that the marked text reaches the acoustic graph and produces a finite, non-silent waveform. The Amman/Oman error remains in the input. Listening, ASR readback, native C++ comparison and physical-M1 measurement remain open.

| Artifact | SHA-256 |
|---|---|
| Browser `vowel.mjs` | `ef507e50b64a03595b6110d0be93ea372c481eaebb2f34c6b4cdfc7868995c44` |
| Browser `vowel.wasm` | `2bc843a8eb77de06c922513f000e5b95121ddeabca76dea80dcecff07400665b` |
| [Ichkil Q8_0](https://huggingface.co/cstr/ichkil-GGUF/tree/e34a516ccb4105939ac611bb1b665117f8563358) | `58512cdcb82777174786fee001cf03a6c81e527369ae2a4328e32a01070f19fd` |
| [Crisp Tashkeel Q8_0](https://huggingface.co/cstr/CrispTashkeel-GGUF/tree/78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77) | `9f4d5564611149d8f062fb1580c5e6bda22ef7e105ae34f1e5c9408c1c4b73ae` |
| Tiny‑Voca `onnx/model.onnx` | `5e4d26c9188345142080dd84f1382678e8ec066798bdf36607a42ad23ab2d1ca` |
| Exported practice TSV | `3c2458141ea3150a7d74213a819a6d8189b9fe2e0762f3039dbab1f2ac344b7b` |
| Ichkil output TSV | `feee71ccfd44445c16653b0442b97ff3d0157b69c39c34db3a520b4d1a7160b5` |
| Crisp Tashkeel output TSV | `254d7bbe43cfc3c92fa67a76ece5591bdaafe57d3595254be6e3a8cb830acf01` |
| PM2 smoke WAV | `e9a7e6468ca4970cbfcfd77ae99b668a4acfff590811b0740da56b7a50176586` |

The first Node launch tried browser-only streaming and stopped before inference. Instantiating the same pinned WASM bytes through the module callback resolved it. The first audio setup also hit an unsupported symlink on the scratch mount, then a Python invocation with the installed ONNX Runtime hidden by `PYTHONNOUSERSITE`. A verified copy and the existing Python user installation resolved those setup failures. The completed vowel and audio processes peaked at 119,928 and 116,816 KiB RSS, respectively. These are resource observations for the two bounded checks.

## First native comparison fixture

Captured the exact inputs used by the PM2 wrapper for `market:0`, including
66 phoneme IDs and 66 stress values, plus the 66 duration values and 107,520
raw float audio samples before trimming or level scaling. Two calls with the
same inputs produced identical durations and different waveforms. The opset
17 graph contains one `RandomNormalLike` operator. This establishes that
repeated stock ONNX audio is unsuitable for a bitwise waveform gate. The
captured NPZ has SHA-256
`c2c03c4fd754275cfba492e845640b7b185ec51329f94d97757b0461512058e1`.
The next diagnostic should supply identical excitation to the reference and
native synthesizer. A separate fixed-excitation ONNX check was held before
execution when the shared memory cgroup exceeded the admitted usage.

## Port boundary

Start the native voice path with marked text and compare identical phoneme IDs, stress, duration rounding, frame expansion, pitch and source-filter output against the reference. For automatic marks, use the existing CrispEmbed C API or an explicitly configured local adapter first. The checked CrispASR and CrispEmbed heads carry different ggml pins. Treat a combined in-process build as a separate linkage and ABI task. Keep the Arabic front end shared by CLI, Session and server. Retain the Prose font/export for editing and comparison. Any context reranker should earn its place on separate, human-reviewed MSA and listening data, with connected forms, pausal forms and names scored separately.

## Font and Unicode export comparison

Shaped each public practice line through the exact Crisp Tashkeel Prose 0.200
and upstream Tashkeel Kitab 2.000 TTFs with HarfBuzz 15.0.0, using the
crisp-diacritics glyph-to-mark extractor. Also called the deployed browser's
compiled Unicode exporter directly with its two rule packs. Both font/export
pairs agree after NFC on all 78 lines. All four outputs preserve the base text
and receive zero rejections from the same Bayan scorer.

| Reader | Exact Market words | Internal / ending-only misses | Both sides right | Individual targets right |
|---|---:|---:|---:|---:|
| Crisp Tashkeel Prose, font and export | 71/97 | 9 / 17 | 5/33 | 35/66 |
| Tashkeel Kitab, font and export | 71/97 | 9 / 17 | 5/33 | 35/66 |

Prose and Kitab differed on one of the 78 lines without changing a score. On
the separate classical control `عن أبان بن`, Prose proposes `أَبَانِ` and
Kitab proposes `أَبَانَ` in both paths. The Unicode export preserved supplied
marks in the partial-input probe and filled additional positions in those
words. A first assertion expecting whole-word locks failed. An integration
that protects reader choices must apply its own word-level policy before
accepting those additional marks. Crisp Arud is a metrical scanner and was
outside this pronunciation test.

Prose supplied five exact Market readings and seven correct individual meaning
targets that Ichkil missed. An answer-key oracle choosing between the two
outputs would reach 95/97 words, 48/66 targets and 15/33 full pairs. This
measures available candidates on practice data. An automatic selector still
needs independent evaluation. With Crisp Tashkeel as the second candidate
source instead of Prose, the corresponding ceilings were 93/97, 47/66 and
15/33. Compiled font and browser exporter identities follow.

| Asset | SHA-256 |
|---|---|
| Pinned Crisp Tashkeel Prose TTF | `b0235c5b60907f04afdc2a130c74d477d67f47c68f67e83a4ed8939ed16ca561` |
| Pinned Tashkeel Kitab TTF | `2968c37f4a56bc026bb657ad56750a98936c0f1ba5459d771e76f4742aaf9a37` |
| Deployed `export-dart.js` | `1ab8c1ddf9857e615fef9ba14ab61b3cdf0c4993ca2fb11f7e0863cce8c1025b` |
| Deployed `prose.cdr` | `18fca532df76153a49c7fd0827dcfca7f0d54444d425b76e7a0d3e572cfe4067` |
| Deployed `arabic.cdr` | `5efe15ba0099dde67ab90a406cdcee25c20b2dc4517202bcb65c2f7879c45a1a` |

## Larger paired comparison

The [SadeedDiac-25 reader study](https://github.com/CrispStrobe/crisp-diacritics/blob/2817583fb9c96b20c20b2f582f4d33cfba2d1bc4/experiments/arabic-context/hierarchical.md#independent-external-benchmark-sadeeddiac-25)
used the [same Q8 model and WASM digests](https://github.com/CrispStrobe/crisp-diacritics/blob/2817583fb9c96b20c20b2f582f4d33cfba2d1bc4/experiments/arabic-context/q8_local.mjs)
as the practice check. These published counts cover exact words across
1,200 paragraphs, including unmarked reference positions.

| Reader | Classical / 23,530 | Modern standard / 21,850 | News / 6,321 | Total / 51,701 |
|---|---:|---:|---:|---:|
| Crisp Tashkeel Prose | 17,402 | 16,251 | 5,017 | 38,670 |
| Tashkeel Kitab | 17,363 | 16,251 | 5,027 | 38,641 |
| Crisp Tashkeel Q8_0 | 15,911 | 13,103 | 3,546 | 32,560 |

Prose gained 39 classical words over Kitab, tied on modern standard prose
and lost ten on news. The larger gap is between Prose and the neural pilot.
The study has no matched Ichkil or Bayan row. Keep it separate from Market
and the partially marked edition checks. Historical exposure is uncertain.
This panel is evaluation-only. The [later correction trial](https://github.com/CrispStrobe/crisp-diacritics/blob/2817583fb9c96b20c20b2f582f4d33cfba2d1bc4/experiments/arabic-context/residual.md)
failed its validation and control checks, so the existing defaults stand.

## Where to integrate and how to improve the model

CrispEmbed is the right owner for an opt-in comparison and reranker. Start
from Ichkil and evaluate whether taking the font's proposal, a native model's
alternatives or Bayan's specialist output adds candidate coverage. Require
unchanged letters and punctuation, lock supplied marks and abstain when the
context is weak. Keep CATT/Rawi/Qwen as pinned reference arms during this
experiment. Add a contextual model only if it earns its cost by improving
both-readings-correct on independent pairs and catching errors without
replacing already correct readings.

CrispFolio already prefers readings from installed editions, retains a
reader's chosen form and displays alternatives in its marks layer. A local
CrispEmbed option fits there as a second opinion for unresolved words, with
source and model attribution. Leave speech synthesis to CrispASR. This is a
proposed product boundary. [CrispFolio marks workflow](https://github.com/CrispStrobe/CrispFolio#points-and-accents)

Improve Crisp Tashkeel as a separate training experiment with aligned,
licensed Modern Standard Arabic and distinct classical data. Mask missing
labels in partially marked editions, preserve sentence punctuation for
context, and evaluate internal vowels separately from grammatical endings.
Existing training extensions improved supplied-ending recovery while reducing
whole-word agreement. Hold out editions and authors as well as contexts, and
use independently elicited, native-reviewed names and ambiguity pairs for
speech. Keep published Bayan practice results as diagnostics. Validate a
candidate against Ichkil and the fonts on the same hidden review set before
promoting it. [Crisp Tashkeel training extensions and tradeoffs](https://github.com/CrispStrobe/CrispEmbed/blob/7ecf0e26f30a5676e80e1c01bc057865cb117a0e/docs/validation/nlp/vowels/README.md#additional-training)

## Integration checkpoint

The table records the original local branches. The selector checks whether a second
Arabic GGUF agrees with an existing doubtful alternative at the same UTF-8
span. The Folio integration exposes the corroboration in opt-in
`folio marks --second-opinion=yes` review, with edition readings and reader
choices protected. The training recipe retains punctuation, masks absent
labels in partial editions, and scores internal vowels and grammatical
endings separately. Nahw speech and the existing classical controls are
reserved for evaluation.

| Work | Base commit | Candidate commit | Exact Git tree |
|---|---|---|---|
| CrispEmbed second opinion | `7ecf0e26f30a5676e80e1c01bc057865cb117a0e` | `ab59f40cc0e70d8100cea07c18d3c5cf1e30d556` | `fb3d32bfce1ed8951b9af55a2d1fe98fcd2afaf9` |
| CrispEmbed training recipe | `7ecf0e26f30a5676e80e1c01bc057865cb117a0e` | `4a07b267d8eba6330e716095265220ec45ce9554` | `fbabd99a48605b19ea08a7a1ece8803b9249b9a6` |
| CrispFolio marks review | `a85e772b1b6cda5eccea87db362e63ec91ca62d0` | `41cc466e86a21ef90bbd1e697eb540508db4561a` | `3e29591e59a255f26e296964004b18bf867868dd` |

The [updated training recipe](https://github.com/CrispStrobe/CrispEmbed/blob/ba12e3c33620a25e5b467a0385c1d2147903002a/docs/validation/nlp/vowels/arabic-candidate.md)
builds on CrispEmbed `d281be26b`. Manifest v2 requires explicit editorial
credits. Four of the six new [Folio translations](https://github.com/CrispStrobe/CrispFolio/blob/52c911739ea809db4effea0570f5133ade675854/docs/hq-arabic-etexts.md)
are connected by translators and reviewers and must stay in the same split.
A lone shadda in a partially marked edition is masked for the joint vowel
label. Four Python tests and a metadata-only identity check passed. Human
vowel review, new training and native comparison remain open.

At the initial checkpoint, all three scoped diff checks passed. The training recipe's three pure Python
tests passed, covering provenance and split guards, missing-label masking,
punctuation, and grammatical-ending positions before alif. Those tests use
synthetic fixtures. See the [later Ubuntu result](#single-ubuntu-fallback)
for the native CLI, Dart and incomplete Folio integration checks.

The Colab usage request succeeded. The CPU allocation request for
`crisp-arabic-review-20261228` returned a failed precondition before running
the payload. Colab listed two CPU sessions and one T4 session, with the
specific allocation limit unconfirmed. Kaggle CPU requires mounted inputs
for this offline build, and no existing bundle with the exact source, models,
and dependencies was verified. No native build, model inference, training,
benchmark, or GPU session started for this checkpoint. The local user slice
limit is 5,368,709,120 bytes. Actual readings reached 5,366,767,616 bytes
with a one-minute load average of 12.47 on four available CPUs.

The [hosted runner](../../tools/validation/arabic_second_opinion_remote.py)
has Python AST coverage. The dispatched payload SHA-256 was
`bb63ead08d08378e70538c97f34347e72bbf027a28150f79815d077ba983c631`.
For unpublished source, populate `SOURCE_OVERLAYS` in a temporary copy with
each candidate SHA mapped to its `base`, `tree`, and Base64-encoded
`git diff --binary BASE CANDIDATE` as `patch`. The worker fetches each base,
applies that patch, and checks its staged tree before executing. After CPU
allocation succeeds, run the bound selector and Folio tests and confirm at
least one real eligible suggestion without primary drift. Then compare
against the published font controls on held-out text.

For training, acquire licensed human-reviewed modern MSA and review the
classical annotations before building an author- and work-disjoint manifest.
No eligible modern corpus or trained candidate is available for this
checkpoint. The next model result must include internal and grammatical
scores, native F32 parity, and F16/Q8 checks before any default change.

## Reader validation

The [reader fixtures](../../tools/validation/arabic_reader_cases.py) pin
three classes of evidence from the CrispFolio Arabic review. The compared
reader source was `9f88cc8f03f486f9ce53018199d8f274e910dd7c`.

| Class | Selection | Expected evidence |
|---|---|---|
| Classical edition | Qaṭr al-nadā refs 24.1, 94.1, and 230.1, from the exact published CSV | Preserve base text, punctuation, and the 15, 5, and 30 premarked words verbatim when whole-word protection is requested |
| Speech transcripts | Nahw rows 5, 6, 7, 8, 9, 11, 13, and 18, each grouping at least three speakers | Separate recovery of 78 internal and 22 word-final positions carrying the same nonempty marks across the aligned readings |
| Authored grammar fixtures | Four sentences covering two senses of العلم, a genitive plural, and a genitive with shadda | Separate 12 supplied internal positions and four explicit grammatical endings |

Qaṭr is a CC BY-SA 4.0, partially pointed reading witness and is used here
for source preservation. Nahw's CC BY 4.0 transcript evidence is a
multi-reader agreement measure. Final-letter agreement alone cannot verify
grammatical case. The four authored grammar fixtures are small diagnostic
examples awaiting independent review. [Qaṭr acquisition and source
attribution](https://github.com/CrispStrobe/CrispFolio/blob/9f88cc8f03f486f9ce53018199d8f274e910dd7c/docs/ARABIC_WIKISOURCE_QATR.md) ·
[Nahw speech reference protocol and attribution](https://github.com/CrispStrobe/crisp-diacritics/blob/eca51fee066d65bfac9ac5b975b65e78211ffba4/experiments/arabic-context/speech.md)

The exact published Prose Unicode exporter ran on all 15 inputs. It kept the
base text and punctuation on all of them. It preserved 4 of 50 premarked
Qaṭr words byte-for-byte, with counts of 0/15, 0/5, and 4/30. Speech agreement
was 76/78 internal and 18/22 final positions. The grammar fixtures yielded
8/12 internal marks and 1/4 endings. This exporter result concerns the
Unicode rules used by the Prose font, with prior HarfBuzz evidence recorded
above. The [per-case receipt](arabic-reader-prose-20261228.json) includes the
exact compiled exporter and rule pack hashes.

The [offline preservation audit](arabic-reader-prose-preservation-20261228.json)
compared marks on each letter of those 50 premarked words. Prose kept
**92/92 supplied signs**. It added 128 signs to 46 words, left four words
verbatim, and produced no conflicting vowel pairs on those words. The
additions have no independent correctness labels. Keep whole-word protection
when reproducing an edition or a reader choice. Both hosted validation
paths still require verbatim output from Ichkil and Crisp Tashkeel.

Reproduce the check with the three cached files `qatr.csv`, `export-dart.js`
and `prose.cdr`. The command checks all three hashes before executing Node.

```sh
python3 tools/validation/arabic_reader_cases.py CACHE_DIR
```

Python source checks and bounded controls passed for the two input hashes,
mixed-pointing counts, speech grouping, grammar labels, protected-word
mutation, UTF-8 previews, and suggestion gains and losses. The lightweight
local export took 2.96 seconds, with a reported maximum RSS of 159,376 KiB.
There was 3,354,042,368 bytes of user-slice usage before that probe.

The Colab CPU request `crisp-arabic-reader-20261228` received an allocation
precondition failure before the payload ran. It used the same three candidate
trees from the integration checkpoint, with the new `--reader-cases` option.
The exact submitted payload SHA-256 was
`e52f424f41a1b60f820755aa56dbe7f1aac4165ec5112b8eee49411af8848573`.
The Kaggle account inventory returned no verified offline source and dependency
bundle for the two native and Dart builds. The [later native run](#single-ubuntu-fallback)
covered both models. The Folio end-to-end smoke still needs a hosted run.

After hosted CPU admission, run the pinned contract and reader cases. Keep
the number of suggestions, corrected positions, and regressed positions
visible separately, including when a passage has zero eligible suggestions.
The reader panel is gated on an actual useful suggestion, exact preservation
of source and saved readings, and independent review of the compared
passages. Use the existing vowel-provenance panel and explicit reading-choice
action for that integration. No reader UI change was staged at this checkpoint.

### Offline Kaggle CPU

Colab listed two CPU sessions, down from two CPU sessions and one T4 in the
earlier check. A single retry with the pinned reader payload still returned
an allocation precondition failure before execution.

The [Kaggle worker template](../../tools/validation/arabic_second_opinion_kaggle.py)
uses the existing standalone diacritizer target and builds a thin dispatch
around the exact candidate's CLI parser, inference, selector and JSON code.
It runs the C++ contract executable, then scores both real models and the
suggestion preview on the same reader controls. This covers the standalone
native path. The full CrispEmbed entry point and CrispFolio Dart path still
need separate runtime validation.

A private task-specific input dataset was created and Kaggle reported it
ready. It contains the six checked inputs and their attribution, with no
cached compiler or shared tooling. The source archives embed these Git
commits in their headers, and their SHA-256 digests are part of the worker.

The thin dispatch and the candidate's exact `diacritize_cli.cpp` both
passed a C++17 syntax-only check against the pinned archive. Compiling,
linking, and running the selector remain part of the hosted job.

| Archive | Commit | SHA-256 |
|---|---|---|
| CrispEmbed standalone subset | `ab59f40cc0e70d8100cea07c18d3c5cf1e30d556` | `41f0385c2c835da8dd2f7288b6286a969279ef296fef2953ed9c288b9d30d4c4` |
| ggml build input | `1954f130d2ba20a40cd026b321edb61603b67906` | `c5ebbbe4c1771d4adeec2cb012e6a34df7de75121bfe0420634fef229c98d169` |

The initial kernel submission for `crisp-arabic-reader-cpu-20261228` was rejected
with `Maximum batch CPU session count of 5 reached`. No version was
queued by that submission. [Version 2](#kaggle-v2-and-whole-word-agreement) later completed. The data slug is `crisp-arabic-reader-input-20261228` under the
configured account. The prepared single-file payload has SHA-256
`e5378d26e04ea089b79d326bf9e4b209105fd07a57ae5290f031dc501dd25393`.
Colab also refused one allocation for its high-memory CPU shape.

For the historical script, replace `READER_TEXT = None` and
`CONTRACT_TEXT = None` in the worker template with the Python string
representations of `arabic_reader_cases.py` and
`arabic_second_opinion_remote.py` from this checkpoint. Run with internet,
GPU and TPU disabled. Read `arabic-reader-native.json` only after a worker
completes successfully. Independently validate the full CLI and Folio
before adding the reader panel.

### Single Ubuntu fallback

The existing Heavy CPU workflow accepted one Ubuntu job on
`codex/arabic-reader-cpu-20261228` at
`1ca8d0d24464eaea0bf432919b29122054dcf58e`. It was queued at the
09:06 UTC check on December 28. No runner step had started at that check.
[GitHub Actions run 52262604042](https://github.com/CrispStrobe/CrispASR/actions/runs/52262604042)

The 25-minute script checks the exact CrispEmbed and CrispFolio candidate
trees from the integration checkpoint. It builds the full CrispEmbed CLI
and its contract test, checks the reader cases against the pinned weights,
runs the focused Folio Dart tests, and checks Folio CLI baseline preservation
if both prerequisites pass. The run writes `arabic-reader-validation.json`
to its artifact. The existing training controls were outside this dispatch.

The run completed on December 28 at 09:44 UTC. The pinned CrispEmbed full
CLI built on Ubuntu. The C++ contract and both Python CLI tests passed.
Folio's five Dart tests and all three targeted analyzer invocations passed.
The [downloaded receipt](arabic-reader-ubuntu-52262604042.json) is byte-exact
to the workflow artifact, with SHA-256
`5fecd228963767231edb1fdc3eca0a169ebafc5ea259969237f3e7d77b4c0289`.

| Method | Qaṭr premarked words preserved | Speech internal | Speech final | Grammar internal | Grammatical endings |
|---|---:|---:|---:|---:|---:|
| Ichkil Q8_0 | 50/50 | 74/78 | 20/22 | 10/12 | 4/4 |
| CrispTashkeel Q8_0 | 50/50 | 56/78 | 16/22 | 10/12 | 1/4 |
| Prose Unicode export | 4/50 | 76/78 | 18/22 | 8/12 | 1/4 |
| Ichkil with all offered suggestions previewed | — | 75/78 | 19/22 | 10/12 | 4/4 |

The selector offered one suggestion in Qaṭr, four in the grammar fixtures,
and four in the speech prompts. The preview corrected one agreed internal
position on Nahw row 6 and regressed one agreed final position on row 13.
It made no measured change on the grammar fixtures. The four original CLI
probes produced zero suggestions and kept their primary responses intact.
This sample provides no net measured gain to justify adding the reader panel.

The job concluded red because the Folio CLI smoke expected `libcrispembed.so`
before the build had requested the `crispembed-shared` target. It stopped
before invoking Folio. The [harness repair](https://github.com/CrispStrobe/CrispASR/commit/c289af8ddc899f0916d516f61ac5a5a08323be3c)
builds the missing target and gives an explicit error if its file is absent.
The local mock passed for target selection, missing-file handling, and
passing the resolved library to Folio. A hosted run of the repaired smoke
is pending. The completed model and Dart tests were reused for this receipt.

The next reader receipt adds `offered` and `scored_mark_changes` alongside
the existing totals. Each offer carries its original UTF-8 byte offset and
length, the primary reading, and the suggestion. Each scored change carries
the expected, primary, and suggested marks and the two correctness flags.
Matching zero-based Arabic word indices join the entries. Offers with no
exact scoring-word span retain the byte range and a null index. The earlier
Ubuntu receipt lacks these details, so it cannot identify the exact readings
behind the two observed changes.

The three lightweight Python tests cover repeated words across mixed
scripts, changed marks with equal reference scores, and offers without an
exact scoring-word span. The refreshed offline payload uses the same mounted
inputs. Its SHA-256 is
`8b26c82f2195dccb8942b10730370363e494036fcb8deb2883bbf9e4c3240eba`.
That payload has not been submitted.

The Folio smoke now selects the grammar passage with the most native offers.
It checks each returned opinion against Folio's displayed doubtful
alternatives and verifies the rest of the response against baseline. That
test can report that Folio abstained on a native offer. The two candidate
product trees and the rollout decision stay tied to hosted evidence.

### Offline suggestion review

Read either the Ubuntu artifact or the standalone Kaggle receipt without
starting a provider job.

```sh
python3 tools/validation/arabic_reader_review.py docs/validation/arabic-reader-ubuntu-52262604042.json
```

The report groups scored mark changes by offer. It distinguishes a
correction, a regression, and a suggestion that does both. Capturing the
number of reference positions for each word also distinguishes unchanged
scores from unscored offers. Unmatched spans and changes that cannot be
attributed to one offer remain visible for review.

The archived Ubuntu run still reports nine aggregate-only offers, one
correction, and one regression. Its receipt remains byte-for-byte identical
to the artifact. Seven lightweight tests cover the archived format, coverage,
individual outcomes, and inconsistent receipt counts. An earlier offline
worker was staged with payload SHA-256
`14c49aaca7284f44d60b70bff643f457e3fdbb1f5cee4fd89a6dc375de7aaa69`.

### Kaggle v2 and whole-word agreement

The private CPU kernel `crisp-arabic-reader-cpu-20261228`, version 2,
completed with [this native receipt](arabic-reader-kaggle-v2-20261228.json)
(SHA-256 `55fcae39253e483d8ff35ba87482fa9732ab70ca8e1dd756b47c81900a700f64`).
It built the standalone native library and thin CLI, passed the C++
contract, and ran both Q8 models. It reproduced the Ubuntu results for
four CLI probes, protected words on all three Qaṭr passages, and every
shared method and score transition on the 12 scored inputs. The models
preserved all 50 premarked words. The Prose exporter was outside this job.

Version 1 stopped before compilation. The dataset listing showed expanded
source directories where the worker expected Git archives. Dataset v2
stores those same archives as `embed-candidate.bin` and `ggml-cpu-source.bin`.
All six original digests and both Git revision checks passed. To reproduce
the submitted file, use the worker template with the two opaque filenames
and embed both Python modules from `7ea57d7548a7e8955f413727d383387a43b3a386`
as described under [offline Kaggle CPU](#offline-kaggle-cpu). The resulting
script SHA-256 is `c7f2e5024212cce9ea092401ffbfa49858c1ae52cdb9d50c5285df9829964933`.

Five of nine suggestions fell on words without reference positions, including
both offers on the knowledge fixture. On Nahw rows 5 and 6, the proposals for
الهدية and جميلة changed no scored position. Neither word had a unanimous
transcript reading. The other two suggestions changed one scored mark each.

| Nahw row | Ichkil | Offered | Unanimous transcript | Effect |
|---|---|---|---|---|
| 6 | وُجِدَ | وَجِدَ | وَجَدَ | First vowel improved, second vowel still incorrect |
| 13 | النَّمْلَةُ | النَّمْلَةَ | النَّمْلَةُ | Correct final vowel lost |

All eight aligned speakers agreed on each of the two words above.
Accepting the suggestions would reduce exact agreement from 1/2 to 0/2 on
that small subset. This measures agreement with the pinned Nahw transcripts.
It cannot establish general accuracy or pronunciation quality. Preserve
the primary reading and keep the optional reader panel on hold.

For the whole-word breakdown, supply the original Nahw JSONL from the
[reader fixtures](../../tools/validation/arabic_reader_cases.py). The offline
review checks its digest against the receipt and pin, matches word indices
and UTF-8 byte spans, and compares NFC readings. It requires a marked
reference shared by all aligned transcripts and at least three speakers.
See the [Nahw source and attribution](https://github.com/CrispStrobe/crisp-diacritics/blob/eca51fee066d65bfac9ac5b975b65e78211ffba4/experiments/arabic-context/speech.md).

```sh
python3 tools/validation/arabic_reader_review.py docs/validation/arabic-reader-kaggle-v2-20261228.json --nahw CACHE_DIR/nahw.jsonl
python3 -B -m unittest discover -s tools/validation -p 'test_arabic_reader_*.py'
```

### Additional Nahw prompts

On 29 December 2026, version 3 of the same offline Kaggle CPU kernel
passed the native contract and evaluated the remaining 123 prompts
with at least three aligned speakers. It excluded the eight original
prompts before inference. The 53 matching prompts have four to eight
words, multiple distinct transcriptions and agreed marks at both internal
and final positions. The other 70 meet the speaker requirement but fall
outside at least one of those conditions.

| Prompts | Measure | Ichkil | Crisp Tashkeel | Ichkil accepting all offers |
|---|---|---:|---:|---:|
| 53 matching | Exact marked words | 104/174 | 85/174 | 103/174 |
| | Internal positions | 532/541 | 471/541 | 531/541 |
| | Final positions | 122/141 | 111/141 | 120/141 |
| 70 broader | Exact marked words | 82/151 | 58/151 | 76/151 |
| | Internal positions | 476/494 | 409/494 | 471/494 |
| | Final positions | 99/107 | 86/107 | 97/107 |

Exact agreement requires identical NFC word readings across every aligned
transcript and at least one supplied sign. Extra marks can break that
agreement while still recovering every supplied sign. A transcript can
be partially marked. These counts describe the transcripts and cannot
establish pronunciation quality or grammatical correctness.

Of 27 offers, 10 lacked a unanimous word reference and six missed it
with both readings. The matching set had two corrections and three
regressions. The broader set had zero corrections and six regressions.
Across the two sets, the two corrections were لَسْتَ → لَسْتُ and
تَكَلَّمَ → تَكَلَّمْ. On agreed positions, accepting all offers fixed
four and spoiled 14. Keep Ichkil preferred and the panel on hold.

The [native receipt](arabic-reader-kaggle-v3-20261229.json) has SHA-256
`df4de391faec81a6c78e5c9455aff220aa490f456dbc4f6f730c793a43c3162d`.
All six input hashes, source revisions and CPU settings match v2.
Set `FOLLOWUP = True` in the Kaggle template and embed the reader and
remote modules as above. The submitted script SHA-256 was
`ae4e00f85e3e30580ee553543dc52a21a9b419cd058b382b2a13e20869ed5ca2`.
Run the offline review with this receipt and the same pinned Nahw file
to check each offered word. No Folio, GPU or training job ran here.

### Folio integration gate

The [networked worker](../../tools/validation/arabic_second_opinion_remote.py)
accepts `--folio-cli` with `--embed-source` and `--folio-source`. Use the
original selector and Folio trees from the integration checkpoint. The
worker builds `crispembed-shared`, checks the marker and word-reader symbols
in the Dart process and invokes the package CLI. A forwarding helper records
the actual UTF-8 input and JSON response. A displayed opinion must match a
native offer at that exact occurrence and be among the displayed doubtful
alternatives. Baseline drift fails the check. The knowledge probe requires
a native offer. Folio abstentions are recorded separately.

Colab refused the CPU allocation before execution. Twenty lightweight tests
passed, including mock forwarding and comparison with the Kaggle artifact.
The full Folio command with real native inference still awaits hosted proof.

### Blind review of the nine offers

Download the [Arabic form](arabic-reader-blind.html) and open it locally in a
browser. Give each independent reviewer only that file. It contains nine
source passages with the specific occurrence highlighted, including separate
questions for two words in one sentence. It contains neither model's answers.
The reviewer supplies a code and a complete reading in connected speech, or
marks the case ambiguous or skipped. The form generates a local JSON download.
Keep the answers private. Unsaved entries disappear on reload.

Score a returned file from the repository root with Python 3.11 or newer.

```sh
python3 tools/validation/arabic_reader_blind.py arabic-review.json
```

The scorer checks the frozen Kaggle receipt digest, requires a decision for
each distinct UTF-8 occurrence and compares NFC readings with both candidates.
It reports ambiguity and skips separately. A reviewer can supply a third
reading. The tool checks spelling and basic mark consistency. Completeness
and grammatical quality still require a human. Compare reviewers independently
before resolving disagreements. These nine selected examples cannot estimate
general accuracy or qualify training data.

All nine passages matched the pinned source texts. The 23 reader tests
passed. A Node DOM mock exercised incomplete, invalid and completed forms
through the JSON scorer. Browser and human review remain pending. The
[commentary review tool](https://github.com/CrispStrobe/crisp-diacritics/blob/202dfe01488b20ec137c49ec5ad48664965adaf7/experiments/arabic-context/adjudicate_review.mjs)
handles a separate set of letter-level annotations.
