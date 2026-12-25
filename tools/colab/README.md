# GPU test: the cost of checking a draft

Speculative decoding only pays if the model can check several draft tokens for
about the price of one decoder step. `verify_cost.py` measures that with the
real encoder and the real batched decoder graph, for one clip and for batches.
It clones the repository, builds one program for the GPU at hand, downloads the
public Nano Q8_0 model and prints a table and one JSON line. It needs no token.

- **Notebook:** open [verify_cost.ipynb](verify_cost.ipynb) in Colab, choose a
  T4 GPU and run all cells.
- **Terminal:** `colab run --gpu T4 tools/colab/verify_cost.py`, with Google's
  [google-colab-cli](https://github.com/googlecolab/google-colab-cli).
- **Any machine with CUDA:** `python3 tools/colab/verify_cost.py`.
- **Rehearsal without a GPU:** add `--cpu`.

Limits: every batch repeats one 11 s clip, so all its sequences are at the same
position. A real batched verifier also has to handle sequences that accept
different numbers of tokens, which is not built. On a GPU, checking several rows
at once is not bit-identical to single steps; the last column counts how many
tokens agree with greedy.
