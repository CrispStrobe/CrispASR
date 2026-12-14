# Issue #674: loops that beam 5 does not fix

When a speaker repeats a word many times (ほら about 15 times, おら about 8),
Cohere Transcribe 2 loses count, repeats it up to the 512-token limit and never
reaches the speech after it. The loop was detected, but the beam-5 retry looped
as well and the bad text was kept.

transformers 5.27.1 (fp32, CPU) loops on the same windows of the same clip, with
the 2B and the Nano model: it is the model, not the port or its quantization.

## Recovery

If beam 5 loops too, the chunk is cut at the quietest 100 ms of its middle half
and both parts are encoded and decoded on their own (greedy, then beam 5). A part
that still loops is cut again while it is at least 2 s long. Nothing is deleted
from a transcript. A part that cannot be recovered is kept and reported on stderr
at every verbosity.

## Result

The attached 119.2 s clip, 2B Q8_0 and Nano Q8_0, Q4_K and F16, seven chunk
limits (35, 25, 20, 15, 10, 8, 5 s), beams 1 and 5, verbatim and clean: 64 runs
on x86-64 CPU runners, none with a loop left and none with an unrecovered part.
Word times were complete and monotonic in all of them.

2B Q8_0 with default options, before (the report) and after:

| | Before | After |
|---|---|---|
| Tokens | 1167 | 346 |
| Longest run of ほら | 219 | 15 |
| Longest run of おら | 193 | 2 |
| `適正重量をオーバーすると`, `右の魚取りたい` | missing | present |

The #672 clip (Nano, 25 offsets, two modes, three precisions): 43 of 150 decodes
looped; beam 5 recovered 39 and the split the other 4. Ten minutes of the same
French meeting triggered no retry.

These runs also used the exact window and filterbank of the separate front-end
fix, which is why beam 5 recovers a different number than in the #672 note.

## Limits

- Cost: a looping chunk is decoded up to its token limit twice before the split.
  The clip took 101-168 s on a 4-core CPU with the 2B model at the default limit,
  and 27-105 s with shorter ones.
- With the default limit, `嘘嘘嘘ですよ。攻撃されるかな?` is still missing in most
  runs. That chunk does not loop; the model skips the phrase, in transformers too.
  `-ck 15` restores it with the 2B model.
- The repeat counts are the model's and were not checked against the audio.
- Not tested: CUDA, Metal.

## Chunk length

`-ck` / `--chunk-seconds` had no effect on this backend. It now sets the longest
chunk, up to the model's 35 s. `CRISPASR_COHERE_V2_CHUNK_SECONDS` still works; the
shorter of the two applies.
