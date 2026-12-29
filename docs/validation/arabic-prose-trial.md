# Arabic prose adaptation trial

This is an experimental continuation of [Crisp Tashkeel Q8_0](https://huggingface.co/cstr/CrispTashkeel-GGUF/tree/78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77). The question is whether a small amount of publisher prose transfers to the later Nahw checks without changing the model graph. Keep Ichkil preferred. Keep this trial separate from the [reviewed-corpus recipe](https://github.com/CrispStrobe/CrispEmbed/blob/ba12e3c33620a25e5b467a0385c1d2147903002a/docs/validation/nlp/vowels/arabic-candidate.md). Publisher marks are partial observations. They lack the individual human adjudication needed for that recipe.

## Fixed inputs

Use the [reader CPU inputs](bayan-arabic-frontend-20261228.md#kaggle-v2-and-whole-word-agreement) and the first six texts from the [CrispFolio registry](https://github.com/CrispStrobe/CrispFolio/blob/52c911739ea809db4effea0570f5133ade675854/tool/hq_arabic_dense_supplement.json) at [source revision 8346d7ae](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/8346d7ae9212e6d7517a0836b02aa7cea7e69278). Preserve the exact bytes under each Hindawi number with a .txt suffix. Include credits.txt with the registry credits, source URLs and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence. These are modern Hindawi translations in Andreas Hallberg's [Arabic E-Book Corpus, v1](https://doi.org/10.5878/7rbh-gy93).

| Use | IDs | Works |
|---|---|---|
| Fit together | 60835807, 47360402, 72647050, 18528352 | Heidi, The Call of the Wild, Around the World in Eighty Days, Chinese fairy tales |
| Development | 48246418 | Robinson Crusoe |
| Evaluation | 83091497 | The Red Badge of Courage |

Translator and reviewer overlaps link the four fit texts. The split preserves [prior research assignments](https://github.com/CrispStrobe/crisp-diacritics/blob/2817583fb9c96b20c20b2f582f4d33cfba2d1bc4/experiments/arabic-context/dense.md). Historical exposure outside this experiment is unknown. Reserve aligned Nahw sentences first, then evaluation and development before fitting. Reject overlapping normalized lines and eight-word sequences. The training stream follows the pilot's Arabic tokenization and 128-character window. No Nahw answers enter optimization or checkpoint selection.

## Method and decision

The [worker](../../tools/validation/arabic_adapt.py) reconstructs the two bidirectional LSTMs from the specific SHA-checked pilot. It restores transposed recurrent weights, combined biases and Q8_0 inputs. It masks blanks, standalone shadda and unsupported labels from the supervised loss. On unknown Arabic labels, a distribution-matching penalty with weight 0.6 discourages drift from the pilot. The model uses up to four CPU epochs with AdamW at 0.00035. Select by development accuracy including the initial checkpoint, breaking ties in favor of the earliest epoch. The export retains the tensor layout, uses a trial name and stores the digest of the adapted floating-point tensors as source identity.

Check at least 98% native versus PyTorch decision agreement on the first twelve development contexts before and after fitting. This is a conversion sanity check. Compare actual native decisions on Crane's supplied internal and final labels, then on Nahw's original eight, matching 53 and broader 70 separately. Count exact marked consensus words independently of individual marks. Nahw was previously inspected and remains a transfer diagnostic. A candidate needs independently reviewed material and classical regression checks before release.

## Reproduce

Use the [CrispEmbed text codec](https://github.com/CrispStrobe/CrispEmbed/blob/ba12e3c33620a25e5b467a0385c1d2147903002a/tools/diacritics/train/arabic_text.py) from the cited commit.

```sh
python3 tools/validation/pack_arabic_adapt.py arabic_text.py arabic-prose.py
python3 -B -m unittest discover -s tools/validation -p 'test_arabic_*.py'
```

Submit the generated Python file as a private Kaggle CPU script with both input datasets mounted and internet disabled. Packed script SHA-256 is `46cad6447d2deefdcc86b353e343a0e5aa16306abcea1f6feee6759b607bdafb`. Keep the experimental weights and source credits together. Only a completed run with adapt.json and a verified output hash qualifies as a measured result.

## 29 December checkpoint

The six publisher files passed their pinned SHA-256 checks and the private
input dataset became ready. The 28 lightweight tests passed. Repacking the
worker reproduced the submitted bytes. Kaggle returned HTTP 429 at
`SaveKernel`, including after a five-minute cooldown. No run was confirmed.
Both standard and high-memory Colab CPU allocation requests returned
Service Unavailable before execution. No new VM remained active.
Weight import, fitting, conversion, native parity and comparative evaluation
remain unrun. The published Q8 weights are unchanged.

When admission resumes, first check for an existing `arabic-prose-trial-20261229`
version. If absent, use the prepared payload with the existing private
`crisp-arabic-reader-input-20261228` version 2 and
`arabic-reader-adaptation-texts-20261229` inputs.
