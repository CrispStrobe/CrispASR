# MOSS-Transcribe-Diarize repetition recovery

[PR #831](https://github.com/CrispStrobe/CrispASR/pull/831) head
`d9421a418f3eeedf1436dafbc29a11cc9a63671f` fixes the original review
findings. Every recursive attempt gets the token budget for its own duration,
and invalid input clears the prior loop status. Local integration includes
main `0107b116e780ed73df6323e242768f2acc8a9445`. The two main merges left
the qualified implementation and test bodies byte-identical.

Run `python3 -B tests/test_session_metadata.py -v` from the repository root.
All 17 model-free cases passed. The two new cases compile the production
session split, timestamp shift and MOSS packaging functions, using fixed
decoded text and loop flags as inputs. With 45 seconds of quiet synthetic PCM,
the fixture split into 15 and 30 seconds, then split the 30-second retry into
10 and 20 seconds. At 10 tokens per second it set budgets of 450, 150, 300,
100 and 200 tokens for the five attempts. The result kept the three ordered speaker
spans at their absolute times. With splitting disabled or a failed half, the
original 45-second result was retained.

A separate strict C++17 control ran the existing MOSS guard test body
against the production guard header. The repeated token pair triggered at
192 tokens and repeated lines with advancing timestamps stayed clear.
The control also compiled the production invalid-input prefix and loop
accessor to check null PCM, zero-length PCM and a null context.
Clang-format 18.1.8 passed on the four touched native source and test paths.

These are local orchestration and token-sequence controls. The contributor's
RTX 3060 results remain separate [on the PR](https://github.com/CrispStrobe/CrispASR/pull/831).
The PR's 12 workflows recorded `action_required`, with zero job checks in
the rollup. Approval and green exact-head hosted checks remain required.
See the [original CI run](https://github.com/CrispStrobe/CrispASR/actions/runs/53015280534).
