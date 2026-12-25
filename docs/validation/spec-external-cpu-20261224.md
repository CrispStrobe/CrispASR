# SPEC-08 external draft CPU qualification (2026-12-24)

All four [matrix jobs](https://github.com/CrispStrobe/CrispASR/actions/runs/51539085094)
passed at PR #748 head `440a7d4e3f044d09b5655bf56bb224c7f3eb6c7a`,
merge checkout `1568092bfe4b4cce7c29a08c0b666c49a138295a`, ggml
`78f79429f4ed1a4051ca880b0c01a543f1e7ebff`. All 64 shadow runs used a
valid draft and matched the target's scalar greedy token IDs and EOS.
The [protocol](../spec-external.md) used four CPU threads, one English
and one German recording, K=8 and K=16. Each cell has one warmup and
three measured runs, giving 48 measured pairs in total.

## Measured results

> **Correction, 24 December 2026.** The Qwen verifier used here could round
> differently from greedy, and on another clip that changed the output. With the
> [exact verifier](spec-qwen-exact-rows-20261224.md), Granite → Qwen is slower
> than greedy. Do not use the Qwen speed ratios below. Cohere is unaffected.

Each cell gives the median paired **estimated stage ratio** followed by
accepted/proposed verification tokens summed across the three measured
runs. Every German run had one correction. English runs had none.

| Draft → target | EN K=8 | EN K=16 | DE K=8 | DE K=16 | Artifact ID |
|---|---:|---:|---:|---:|---:|
| Granite → Qwen | 1.157× (60/60) | 1.224× (63/63) | 1.168× (69/75) | 1.234× (72/96) | 17756255275 |
| Parakeet → Qwen | 0.888× (63/63) | 0.931× (66/66) | 0.883× (69/84) | 0.955× (75/90) | 17755176761 |
| Granite → Cohere | 0.253× (60/60) | 0.247× (63/63) | 0.251× (84/99) | 0.252× (90/105) | 17754309179 |
| Parakeet → Cohere | 0.729× (66/66) | 0.727× (72/72) | 0.733× (87/99) | 0.735× (93/105) | 17753953403 |

The [runner](../../tools/benchmark_spec_external.py) divides target
encoder + prefill + greedy time by target encoder + prefill + replay +
retokenization + full draft time. This charges both encoders and excludes
the second Qwen prefill used to reset the comparison. The four downloaded
artifact ZIPs matched their advertised SHA-256 digests. Reapplying
`assess` and `aggregate` to the stored per-run values reproduced all 16
summaries. Workflow artifact retention is 14 days.

Only Granite → Qwen exceeded 1.0 in both languages. Prioritize K=16 for
a controlled native rerun. The four jobs ran separately, and even the
same Granite reference took very different times. At K=16 its median EN
draft time was 221.3 ms in the Qwen job and 12,164.6 ms in the Cohere job.
Repeat on the same host before attributing timing differences to a target.
These two clips establish neither corpus WER nor production latency.
Ordinary greedy decoding remains the default.

## Inputs

Granite used the official Transformers 5.16.0 reference. Parakeet and
both targets used native GGUF inference. Revisions and weight digests
come from the acquisition receipts. See the [model attributions](../spec-external.md).

| Model repository | Format | Revision | Weight SHA-256 |
|---|---|---|---|
| `ibm-granite/granite-speech-5.0-470m-turboctc` | safetensors | `b8e0718e5b6d70b2e079add8a07c7689c95b89f1` | `5b569c3744c42a9172ac976881539926b66176d03fbaaa3c51b5d2960067f6fc` |
| `cstr/parakeet-tdt-0.6b-v3-GGUF` | Q4_K | `dff69b0e675921ffd5a6133f5fbe2aac690d3ec3` | `addef407ab841eef45739e78920fd8c00e63f78eaa823c490e600e0ab58080a1` |
| `cstr/qwen3-asr-1.7b-GGUF` | Q4_K | `e03b1343bb603f92efe9318381465c080634f4f6` | `c63ddb13133829495c8317f5135b2b3a81dd5e4c5f9e3691f5e18c1b87ed8626` |
| `cstr/cohere-transcribe-2.0-GGUF` | Q8_0 | `2965d8452a2b9f951439f66bc287ec469a4118af` | `4f9e7fa9b5af1f4f993d6984f2218ffa38502a8578dc821f99aecefbea561820` |

- English used `samples/jfk.wav`, SHA-256 `59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e`.
- German used [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), `de_de/test`,
  row 1, ID 1738. The original SHA-256 was
  `90d0470adf728783e98cc8dddd51e2c2cbf0d6bf360da65f7d2ac5c3e65876aa`.
  Conversion to PCM16 produced SHA-256
  `97d77a9d323b903dcc10c608521fa07fb78766d4b65d016ba620caae442dece9`.

## Separate SPEC-04/05 correction control

At the same checkout the [Cohere shadow workflow](https://github.com/CrispStrobe/CrispASR/actions/runs/51539085139)
passed all three jobs including synthetic training/export. The Nano and
2B Q8_0 correction reports (artifacts 17752822705 and 17750893623, both
ZIP digests verified) each passed four K=8 JFK runs including warmup.
Each synthetic three-token draft gave two proposals, one acceptance,
one correction and 25 verification forwards with all 26 target tokens
and EOS preserved. This exercises recovery after rejection. A trained
speech head still needs independent held-out evaluation.
