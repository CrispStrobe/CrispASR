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

For byte-identical version 4 and 5 scripts, use CrispASR commit `ae573b5b6ce0943962e652bdffd11f965e04a96f`. Prepare a detached CrispEmbed worktree at the pinned revision. The packer checks the codec bytes, and later modes also check the scoring code and engine from that checkout. CrispEmbed main now defines the codec in `arabic.py`.

```sh
git -C ../CrispEmbed worktree add --detach ../CrispEmbed-arabic-pinned ba12e3c33620a25e5b467a0385c1d2147903002a
python3 tools/validation/pack_arabic_adapt.py ../CrispEmbed-arabic-pinned/tools/diacritics/train/arabic_text.py arabic-prose.py
python3 -B -m unittest discover -s tools/validation -p 'test_arabic_*.py'
```

Submit the generated Python file as a private Kaggle CPU script with both input datasets mounted and internet disabled. Packed script SHA-256 is `46cad6447d2deefdcc86b353e343a0e5aa16306abcea1f6feee6759b607bdafb`. Keep the experimental weights and source credits together. Only a completed run with adapt.json and a verified output hash qualifies as a measured result.

## Private CPU results on 29 December 2026

After new-kernel admission failed, version 4 of the existing private reader kernel ran the identical payload. The [training and native scores](arabic-prose-adapt-20261229.json) record 3,601 training contexts. Development matches rose from 42,900 to 44,888 of 50,795 at epoch four, the selected checkpoint. Native and PyTorch decisions agreed on 992/993 before fitting and 993/993 after export. The downloaded Q8_0 file matched SHA-256 `88faba443b55b34e75f39d116dfd7e859150f8339adce2aad20806e32652b8cf`. The file remains private with attribution. In the raw receipt, `pilot` denotes the eight-prompt Nahw panel. The original weights digest is under `inputs.arabic-q8_0.gguf`.

| Held-out Crane, 815 contexts | Supplied internal / 32,086 | Supplied final / 9,476 | Combined / 41,562 |
|---|---:|---:|---:|
| Crisp pilot | 28,116 | 7,491 | 85.67% |
| Crisp prose trial | 29,842 | 7,999 | 91.05% |
| Ichkil | 31,355 | 8,835 | 96.70% |

The trial reduced errors from 5,955 to 3,721 (37.5%) on supplied marks. Omitted vowels contribute no score. This result measures one translation and cannot establish how often a complete reading is correct.

| Nahw consensus words | Pilot | Prose trial | Ichkil from [v3](arabic-reader-kaggle-v3-20261229.json) |
|---|---:|---:|---:|
| Original 8 prompts | 5/28 | 6/28 | Outside v3 |
| Matched 53 | 85/174 | 99/174 | 104/174 |
| Broader 70 | 58/151 | 67/151 | 82/151 |

On the 123 later prompts combined, exact matches rose from 143 to 166 of 325. Internal matches rose from 880 to 914 of 1,035 and final matches from 197 to 214 of 248. The pilot counts and input digests match v3. This compares the models individually. The earlier second-opinion selector has not been evaluated with the adapted model.

## Classical regression check

Use the same codec path inside the pinned CrispEmbed checkout so the packer can also verify its adjacent engine and scoring sources. Mount the trial GGUF as `arabic-prose-trial.gguf` alongside the two original Thaqalayn CSV editions specified in [the evaluator](../../tools/validation/arabic_classical.py), retaining their credits. Keep the original reader inputs mounted.

```sh
python3 tools/validation/pack_arabic_adapt.py ../CrispEmbed-arabic-pinned/tools/diacritics/train/arabic_text.py classical.py \
    --classical 88faba443b55b34e75f39d116dfd7e859150f8339adce2aad20806e32652b8cf
```

The version 5 payload SHA-256 is `71fbf0d33d054ff5890e9fd81ab94e90b8786360c0bb42b4836aeccd7b678bab`. Compare with the [original Q8 evaluation](https://github.com/CrispStrobe/CrispEmbed/blob/ba12e3c33620a25e5b467a0385c1d2147903002a/docs/validation/nlp/vowels/native.json). Exact matches require the whole mark sequence, including blank slots, on scorable words with at least one mark. Report supplied marks separately since editions can omit vowels.

Version 5 completed. The [paired scores](arabic-prose-classical-20261229.json) reproduce every archived pilot count for both volumes.

| Both volumes | Exact words / 146,206 | Supplied marks / 430,871 | Supplied endings / 110,300 |
|---|---:|---:|---:|
| Pilot | 82,382 (56.35%) | 377,220 | 87,126 |
| Prose trial | 80,278 (54.91%) | 377,375 | 87,308 |

The trial corrected 4,129 words and lost 6,233. Supplied endings account for the small gain in individual marks. Internal supplied matches fell by 27. The whole-word regression rules out a general replacement even though the trial helped on modern prose.

Keep Ichkil preferred and retain the original Crisp pilot. For the next training experiment, mix in classical training passages with their original supervision. Reserve separate classical development material for checkpoint selection alongside modern prose. Keep both evaluation volumes and the speech panels out of selection. Obtain fresh, independently reviewed passages before making a release decision.

## Mixed continuation

For the byte-identical version 6 script use CrispASR commit `cf6821872f465e42e1f227fddba369f9ec268527`. Version 6 starts from the original pilot. It uses the same four modern training works and adds up to 1,800 shuffled windows from al-Kāfī volume 8. The [replay code](../../tools/validation/arabic_mixed.py) retains the original pilot's targets on marked classical words, including blank slots. Unmarked words supply context. Modern supervision remains restricted to supplied vowels.

Use the [CrispEmbed edition manifest](https://github.com/CrispStrobe/CrispEmbed/blob/ba12e3c33620a25e5b467a0385c1d2147903002a/tools/diacritics/train/arabic_sources.json) and attribution for `al-kafi.csv`, `al-kafi-vol-1-book-3.csv`, `nahj-al-balagha.csv`, `sifat-al-shia.csv` and `test.csv`. The latter three serve only to exclude overlapping reports. Mount these five files alongside the previous six modern works and two classical evaluation volumes. Use the same offline native build inputs. Keep credits with all private outputs.

The modern development measure counts supplied marks on Defoe. The classical measure counts exact marked words on al-Kāfī volume 1, book 3. Both use the PyTorch training graph in evaluation mode on padded batches. Classical development passages overlapping the reserved modern stream, held-out volumes or controls are excluded. The two al-Kāfī splits share a work and author, so this is a retention check within that work. The native evaluation volumes come from another author. Previous trials have already exposed their aggregate scores.

Reject epochs below the original pilot on either development measure. Maximize the mean of the two accuracies among eligible epochs, choosing the earliest tie. Epoch zero preserves the original bytes. Only a selected continuation runs the paired classical evaluation. Neither the Crane scores, the Nahw answers nor the two classical evaluation scores enter selection.

```sh
python3 tools/validation/pack_arabic_adapt.py ../CrispEmbed-arabic-pinned/tools/diacritics/train/arabic_text.py mixed.py --mixed
# After the private Kaggle CPU run, verify the downloaded files.
python3 -B tools/validation/verify_arabic_mixed.py OUTPUT_DIRECTORY
```

Submitted script SHA-256 `0f7d97fca62ad73b96dff1859449cdb9478ab3d4a3daf9059764148d70a6e51a` matched the downloaded version.

### Result on 29 December 2026

The [version 6 receipt](arabic-mixed-adapt-20261229.json) records 813 eligible classical training windows alongside 3,601 modern windows. The classical development book supplied 331 windows. All four epochs improved modern accuracy and lost exact classical words.

| Epoch | Defoe supplied marks / 50,795 | al-Kāfī exact words / 7,258 | Eligible |
|---|---:|---:|---|
| 0 | 42,900 | 5,721 | Yes |
| 1 | 44,094 | 5,612 | No |
| 2 | 44,542 | 5,605 | No |
| 3 | 44,737 | 5,624 | No |
| 4 | 44,909 | 5,625 | No |

The downloaded export matched the original pilot SHA-256. Both conversion checks returned 992/993. Crane and Nahw reproduced the pilot results. No trained epoch went through native held-out evaluation and no paired classical run was needed for identical weights. The earlier modern-only trial remains private.

A follow-up could balance the number of classical and modern windows per batch. Only 18.4% of training windows were classical here. Whether that imbalance explains the loss remains untested. Keep the same two development requirements.

## Balanced continuation

For the byte-identical version 7 script use CrispASR commit `acdb8d1c94a0c44a5188b10f888759f63fc741d5`. Version 7 tests the sampling ratio with the same data, pilot, random seed, four epochs, 92 updates per epoch, optimizer, loss and checkpoint selection as version 6. The budget remains 4,414 contexts per epoch. Every full batch has 24 modern and 24 classical contexts. The last batch has 23 of each. Equal window counts still allow differences in the number of supervised letters.

The sampler ranks each pool by cumulative visits, breaking ties with the training permutation. It cycles through each ranked pool and interleaves the two streams. Over four epochs each modern context appears two or three times and each classical context ten or eleven times. The verifier checks these ranges, the per-epoch totals and the original splits and starting scores against version 6.

Use the version 6 inputs and replace `--mixed` with `--balanced` in the pack command. Run the same offline verifier. The downloaded Kaggle script matched SHA-256 `2bc676475efbda6230a13a87085e2e2fa8b0a336bcf11adee30dd2bae3ab0b84`.

### Balanced results on 29 December 2026

The [version 7 receipt](arabic-balanced-adapt-20261229.json) passed the offline checks for the exported GGUF, starting scores, sampling budget, coverage and checkpoint selection.

| Epoch | Defoe supplied marks / 50,795 | al-Kāfī exact words / 7,258 | Exact words lost vs pilot |
|---|---:|---:|---:|
| 0 | 42,900 | 5,721 | 0 |
| 1 | 43,804 | 5,679 | 42 |
| 2 | 44,254 | 5,664 | 57 |
| 3 | 44,486 | 5,650 | 71 |
| 4 | 44,601 | 5,634 | 87 |

At epoch one the balanced run retained 67 more exact classical words than version 6 while matching 290 fewer modern marks. Across all four epochs the smallest classical deficit fell from 96 to 42 words. After epoch one every additional epoch gained modern marks and lost exact classical words. These are development results from one seed.

The unchanged rule selected epoch zero. The exported bytes matched the pilot. Only the original pilot was evaluated as the trial on Crane and Nahw. No new classical held-out evaluation ran. Keep the earlier modern-only candidate private. Before another training change, break down classical development regressions by internal marks, endings and positions left blank in the source. Aggregate exact scores alone cannot identify which changes to target.

## Classical development diagnostic

For the byte-identical version 8 script use CrispASR commit `59f74e10afad875a8ced1527f8712b262b51e109`. Version 8 replays version 7 with the same inputs and training budget. It skips native compilation, export and held-out inference. It compares each epoch directly with the original pilot on al-Kāfī development windows. Use the version 7 pack command with `--diagnose` in place of `--balanced`. The downloaded payload matched SHA-256 `c102c5dede68179a4dd65e1139a533d7a50720a2399da415d5b6e55945f609c7`.

A loss changes a previously exact word to an inexact reading. A fix does the reverse. Each changed word appears once under the combination of affected positions in `groups`. A final position is the last Arabic letter of a word. Blank means the edition supplied no mark in that slot of an otherwise marked word. It does not establish that a predicted vowel is linguistically incorrect.

The `transitions` keys give the position category, expected label index and incorrect label index in that order. The `labels` array maps indices to marks. Letter counts include changes within words that remain inexact. The `word_fix` and `word_loss` subsets count affected letters in words that changed exact status. Multiple letters may contribute to a single word.

The [diagnostic receipt](arabic-balanced-diagnostic-20261229.json) reproduces the version 7 history exactly. Run `python3 -B tools/validation/verify_arabic_diagnostic.py docs/validation/arabic-balanced-diagnostic-20261229.json` to reconcile the counts.

| Epoch | Exact fixes | Exact losses | Net supplied internal letters | Net supplied endings | Net internal blanks | Net final blanks |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 150 | 192 | +60 | +4 | −99 | −2 |
| 2 | 164 | 221 | +82 | +18 | −138 | 0 |
| 3 | 166 | 237 | +88 | +13 | −150 | +2 |
| 4 | 176 | 263 | +80 | +24 | −166 | +1 |

At epoch one, 73 exact losses and one fix involved internal blanks alone. All other categories combined gained 30 exact words, for a net loss of 42. The most common inserted marks at internal blanks in lost words were fatḥa (43 letters), kasra (17) and fatḥatan (15). The direction persisted at epoch four, with 117 losses and one fix from internal blanks alone. This suggests testing protection of blank predictions during training. It does not resolve whether each added mark is appropriate for speech.

## Internal blank protection

Version 9 starts from version 7's pilot and keeps its sampler, budget, development panels and selection rule. Only modern training labels are eligible for the new treatment. When the frozen pilot gives a blank probability of at least 0.8 on an internal letter with a supplied mark, that position switches from the supervised loss to the existing distribution-matching penalty. The threshold is an experimental choice. Endings and all classical supervision are unchanged. The protection counts include repeated presentations of the same training context.

Pack with `--protect` using version 7 inputs. The downloaded payload matched SHA-256 `22b8766cbd0cb202c2a10ecdb5e185966c58ad96fd075bca77d690d0134f2b81`. Run the mixed verifier on the private output directory and the diagnostic verifier on its `adapt.json`.

The [version 9 receipt](arabic-protected-adapt-20261229.json) records 5,190 protected positions among 480,332 supplied modern training labels (1.08%). All four epochs improved modern development counts. None retained the pilot's 5,721 exact classical words.

| Epoch | Defoe supplied / 50,795 | al-Kāfī exact / 7,258 | Exact fixes | Exact losses | Net internal blanks |
|---|---:|---:|---:|---:|---:|
| 1 | 43,457 | 5,685 | 121 | 157 | −38 |
| 2 | 43,827 | 5,688 | 142 | 175 | −48 |
| 3 | 44,001 | 5,687 | 152 | 186 | −52 |
| 4 | 44,139 | 5,685 | 167 | 203 | −53 |

The smallest deficit fell from 42 to 33 exact words. At epoch two protection recovered 24 exact words relative to the balanced run at the same epoch, at a cost of 427 modern marks. Relative to the pilot, the protected run matched 927 additional modern marks and 54 additional supplied classical marks. It lost 48 internal blank matches and one final blank match. Whole words still fell short because those changes occurred in different words.

The verifier confirmed that epoch zero won and the GGUF was byte-identical to the pilot. No trained epoch received native held-out evaluation. These single-seed development results support reviewing blank disagreements against the edition and intended speech reading before further tuning. Keep the existing selection criterion and published defaults.

## Review of added internal marks

For the byte-identical version 10 script use CrispASR commit `f63e94f31648407dfb8fcba28c680a84537fbe27`. Kaggle CPU version 10 replayed the balanced run through epoch one. It reproduced 43,804 of 50,795 supplied modern marks and 5,679 of 7,258 exact classical words. All paired counts matched version 8. The sampler took the lowest 24 SHA-256 ranks among the 73 exact losses caused solely by adding internal marks, with the rank computed from the development window and position. The order of the two readings varies by item. The receipt includes context from the edition so each word can be read in place.

One preliminary editorial review found four patterns. The numbers count word occurrences. Several forms recur in nearby sentences. This sample measures the selected error category at one epoch.

| Observations | Occurrences | Examples and interpretation |
|---|---:|---|
| Explicit fatḥa before long alif in the negative particle | 14 | `وَلا` → `وَلَا`. Same reading of the negative particle in context. |
| Duplicate fatḥatan | 5 | `نَفْساً` → `نَفْسًاً` and `أَبَداً` → `أَبَدًاً`. The adaptation added tanwīn to the consonant while retaining tanwīn on the following alif. Both conventions put a single tanwīn in this word. |
| Kasra on the definite article's lām | 3 | `الاشْيَاءِ` → `الِاشْيَاءِ` and similar changes in the words for ratification and names. The normalized source has bare alif where ordinary spelling expects hamzat al-qaṭʿ. The added kasra on lām is unsupported by these readings. |
| Sukūn on the long-vowel letter | 2 | `رُوحٌ` → `رُوْحٌ` and `الْمَخْلُوقِينَ` → `الْمَخْلُوقِيْنَ`. These need an explicit editorial convention before assigning a separate speech error. |

The five duplicate tanwīn items have IDs `203ea21e5c64`, `20b54692fda1`, `2502352ddff1`, `2c5e7b9086b5` and `5af57171d60d`. The three lām items have IDs `056d86f3c0ce`, `107a17068554` and `773110eae3bc`. The two long-vowel sukūn items have IDs `07ada6611385` and `1019d572ce09`. The other 14 items are the negative particle. This review retains the published exact-word scores. It offers examples to use in a separate orthographic validity test.

The [review packet](arabic-word-review-20261230.json) quotes normalized windows from Muḥammad ibn Yaʿqūb al-Kulaynī, *al-Kāfī*, volume 1, book 3, *Kitāb al-tawḥīd*. Stichting Thaqalayn provided the Arabic edition under CC BY 4.0. The comparison normalizes whitespace and Arabic letter and mark sequences with the pinned codec. [Edition](https://thaqalayn.com/book/1) · [Pinned CSV](https://huggingface.co/datasets/cstr/crispfolio-sources/resolve/b4253ecdc1f70891806e56ff7956761b0461601d/authors/al-kulayni/works/al-kafi-vol-1-book-3/thaqalayn/ar-vocalized.csv) · [License](https://creativecommons.org/licenses/by/4.0/)

```sh
python3 tools/validation/pack_arabic_adapt.py ../CrispEmbed-arabic-pinned/tools/diacritics/train/arabic_text.py review.py --word-review
python3 -B tools/validation/verify_arabic_word_review.py docs/validation/arabic-word-review-20261230.json
```

The verifier flags five duplicate fatḥatan pairs and 14 optional fatḥa
variants of the negative particle. It sends the other five pairs to
context review, including the lām and sukūn cases above. The focused
controls cover different conjunctions, a conflicting kasra, and the two
editorial placements of a single fatḥatan.

The version 10 source SHA-256 was `eb4650d9ef80f6e90059bf2d98ab3b1ba30f3127b2304f6b1f18a802afeccb76`. The review uses PyTorch development predictions and a single seed. It has no second editorial reading or audio scoring.

## Duplicate fatḥatan training trial

For the byte-identical version 11 script use CrispASR commit `04304624a79ff0e457d6d8c9dbec6b73e13fcb2a`. Version 11 compares one balanced training epoch with and without a penalty on double fatḥatan at the end of words. Both arms start from the pinned pilot, use 92 updates on the same contexts and restore the same initial PyTorch random state for sampling and dropout. The comparison uses the version 7 optimizer and training loss. The new term has weight 0.6, chosen for this trial, and adds the mean product of the predicted fatḥatan probabilities on a final alif and its preceding letter. The probability includes both fatḥatan labels, with and without shadda. This discourages emitting the mark twice and allows a single mark on either letter.

On al-Kāfī development windows, count predictions with two, one or zero fatḥatan marks on each eligible final pair. Also count those outcomes where the edition has exactly one analyzable fatḥatan on the pair. This metric catches suppression of legitimate endings as well as duplicate output. The original Defoe mark and al-Kāfī exact-word measures still determine checkpoint eligibility. Only development panels enter this run.

```sh
python3 tools/validation/pack_arabic_adapt.py ../CrispEmbed-arabic-pinned/tools/diacritics/train/arabic_text.py tanwin.py --tanwin
python3 -B tools/validation/verify_arabic_tanwin.py OUTPUT_DIRECTORY/tanwin.json
```

The version 11 script downloaded from Kaggle matched SHA-256 `b372a6b5da48cbe7e5fbc34bbca9fbbfa9923c1112d8973361878087756d9c58`.

The [version 11 receipt](arabic-tanwin-20261230.json) reproduced the prior balanced control's exact development scores, inputs and sampling counts. Both arms covered 863 eligible final letter pairs, including 135 with a single supplied fatḥatan in the edition.

| Development measure | Pilot | Balanced control, epoch 1 | Penalty, epoch 1 |
|---|---:|---:|---:|
| Duplicate fatḥatan / 863 | 6 | 26 | 2 |
| Single prediction where edition supplies one / 135 | 107 | 93 | 104 |
| Duplicate prediction where edition supplies one / 135 | 6 | 26 | 2 |
| No prediction where edition supplies one / 135 | 22 | 16 | 29 |
| Classical exact words / 7,258 | 5,721 | 5,679 | 5,692 |
| Modern supplied marks / 50,795 | 42,900 | 43,804 | 43,570 |

The penalty prevented most duplicate outputs and yielded 11 more single predictions than the balanced control on the 135 supplied endings. It also left 13 more supplied endings without fatḥatan. On the full development panels it recovered 13 classical exact words and gave up 234 modern mark matches relative to the balanced control. Both trained checkpoints fell below the pilot on classical exact words, so both arms selected epoch zero. This single-seed PyTorch comparison stops before GGUF export and native or audio evaluation.

## Combining the two training changes

Kaggle CPU version 12 combined the 0.6 duplicate penalty and the 0.8 pilot blank threshold for one balanced epoch. The [receipt](arabic-tanwin-combined-20261231.json) matches the version 11 input hashes, initial predictions and sampling counts. The blank protection redirected 1,313 of 120,508 marked modern training positions.

| Measure | Pilot | Balanced | Blank protection | Duplicate penalty | Combined |
|---|---:|---:|---:|---:|---:|
| Classical exact words / 7,258 | 5,721 | 5,679 | 5,685 | 5,692 | 5,697 |
| Modern supplied marks / 50,795 | 42,900 | 43,804 | 43,457 | 43,570 | 43,388 |
| Duplicate fatḥatan / 863 | 6 | 26 | Unmeasured | 2 | 1 |

The combined treatment recovered 18 exact classical words relative to the balanced control and matched 488 additional modern marks relative to the pilot. On the 135 endings where the edition supplies one fatḥatan, it produced 102 single marks, one duplicate and 32 omissions. The balanced control produced 93 single marks, 26 duplicates and 16 omissions. The original pilot won selection by 24 exact classical words. These are development results from the same seed. The worker saved counts only.

Pack with `--tanwin-protected` alongside the original version 11 inputs. The submitted script SHA-256 was `9df3611dddcf9fbf232446fbc988c123f6e93a2f1615be06dc0fe4dc9f9fcb20`. Verify with the same `verify_arabic_tanwin.py` command.
