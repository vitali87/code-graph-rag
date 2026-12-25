---
description: "UniXcoder install size, latency, throughput and retrieval with PyTorch and ONNX Runtime on an Apple M1."
---

# UniXcoder on PyTorch and ONNX Runtime

**Keep PyTorch for local embeddings.** On this M1, Python ONNX Runtime cut
the installed dependencies by 547 MiB and returned the first embedding
3.4 seconds sooner. It processed 42–44% fewer snippets per second at the
default batch size. Neither Rust build completed that batch within the
memory budget. Both candidates miss a requirement in
[#3472](https://github.com/vitali87/code-graph-rag/issues/3472).

## Default batch of 64, padded to 512 tokens

| Runtime | Download (MiB) | Installed (MiB) | Cold (s) | Rich (snippets/s) | cgr (snippets/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch CPU | 180.5 | 712.3 | 4.60 | 1.28 | 1.17 |
| PyTorch MPS | 180.5 | 712.3 | 3.93 | 2.58 | 2.07 |
| Python ONNX Runtime | 47.6 | 165.0 | 1.18 | 0.72 | 0.68 |
| Rust ONNX Runtime | 34.0 est. | 113.5 est. | 3.95 | Stopped | — |

The Rust size is an estimate for an opt-in wheel. The benchmark stopped
the Rust process when system-wide swap exceeded 10,500 MiB during the
first Rich batch, before cgr ran. A retry with eight rows per forward pass also stopped.
This measures memory pressure on an 8 GiB laptop. It gives no throughput
estimate for Rust at 64 on a larger machine.

## One snippet at a time on CPU

To test the Rust vectors, I repeated the runs with the same 512-token
limit and removed trailing padding. All three CPU paths finished.

| Runtime | Rich (snippets/s) | cgr (snippets/s) |
| --- | ---: | ---: |
| PyTorch CPU | 9.28 | 8.15 |
| Python ONNX Runtime | 5.32 | 3.93 |
| Rust ONNX Runtime | 1.58 | 1.30 |

PyTorch CPU handled about seven times as many snippets per second here.
Both batch size and padding changed, so this run cannot separate their
costs. The next experiment should group similar lengths on PyTorch and
pad only to the longest snippet in each group. Keep the MPS and CUDA paths.

cgr has since done that. Each snippet runs in a batch padded to its own
length, rounded up to 64 tokens. Over 3,000 of cgr's functions that leaves
42% of the tokens and 24% of the attention work. 32 functions took 5 s of
CPU time instead of 30 s and their vectors were bit-identical. On MPS they
took 3.7 s instead of 5.7 s, with a largest component difference of 1.4e-06.
The tables here predate the change.

## Do we get the same results?

Both candidate tokenizers reproduced every input ID across 889 Rich and
25,995 cgr snippets. Both queries and five extra inputs covering empty
text, whitespace, Unicode, special tokens and truncation also matched.

For each of 384 snippets I measured the cosine loss (1 − cosine similarity)
against the corresponding PyTorch CPU batch vector, using float64 for the
comparison. A loss of zero means the vectors point in the same direction.

| Runtime | Largest loss | Median loss | Largest absolute component difference |
| --- | ---: | ---: | ---: |
| PyTorch MPS | 1.05e-10 | 1.31e-11 | 1.33e-04 |
| Python ONNX Runtime | 1.16e-10 | 1.32e-11 | 1.33e-04 |
| PyTorch CPU, single | 1.79e-11 | 1.43e-12 | 4.86e-05 |
| Python ONNX Runtime, single | 1.18e-10 | 1.36e-11 | 1.30e-04 |
| Rust ONNX Runtime, single | 1.18e-10 | 1.30e-11 | 1.33e-04 |

I passed the saved 768-dimensional vectors and both queries through
`cgr_semantic_ranking`, `score_semantic` and `score_semantic_mrr` in
[`evals/semantic_search.py`](https://github.com/vitali87/code-graph-rag/blob/41e868811c780a95f779a68c38c0421b3368cc6a/evals/semantic_search.py).
Every completed run returned the same nine qualified names in the same
order per query. Recall@3 was 1.00 and MRR@3 was 0.67 over the 192 cgr
candidates. Two queries cannot establish parity across a whole repository.
Since the floats differ, use a separate cache namespace and re-embed the
store for any future switch.

## What the sizes include

I subtracted base cgr requirements from the `semantic` extra in `uv.lock`
and summed matching macOS arm64 wheel downloads and file sizes under
site-packages in clean installs, excluding bytecode. All candidates kept
the same vector stores, gRPC and Hub client (23.1 MiB download, 76.1 MiB
installed). The Rust estimate adds the stripped PyO3 extension (1.5/3.8
MiB) and the deflated runtime library (9.3/33.6 MiB). Bundling either
in the core wheel would charge users who never embed.

Weights are extra. The original model and tokenizer took 481.8 MiB.
The FP32 ONNX file took 478.4 MiB plus 3.4 MiB for the tokenizer.
Converting locally would need both copies and the PyTorch dependencies.

## Reproducing the comparison

- Apple M1, 8 GiB unified memory, macOS arm64, CPython 3.12.15, four CPU
  threads. I ran one encoder at a time. CUDA was unavailable.
- cgr [`41e868811`](https://github.com/vitali87/code-graph-rag/commit/41e868811c780a95f779a68c38c0421b3368cc6a)
  and Rich [`v14.2.0`](https://github.com/Textualize/rich/commit/494f83c923ca54ecc943bf5e60c0004e65fbb54e).
  Run `evals.semantic_search.function_snippets` on each package directory.
  Reserve the first two slots of the cgr sample for the targets in
  `evals.constants.SEMANTIC_CASES`. Order the remaining qualified names by
  SHA-256 of their UTF-8 bytes. Take 192 names per package including the
  reserved ones.
- PyTorch 2.15.0, Transformers 5.21.0, `microsoft/unixcoder-base` revision
  `5604afdc964f6c53782a6813140ade5216b99006`, eval mode, gradients off.
  Export `model(input_ids)[1]` with `torch.onnx.export` (opset 18,
  `dynamo=False`, dynamic batch and sequence axes). This keeps cgr's
  pairwise attention mask and masked mean pooling.
- Save the initialized tokenizer backend. With tokenizers 0.23.2, disable
  automatic special tokens. Frame each snippet as `[0, 6, 2]`, up to 508
  content IDs and `[2]`. Right-pad batches with ID 1.
- ONNX Runtime 1.32.0 CPU, sequential execution, four intra-op threads,
  one inter-op thread, all graph optimizations, CPU memory arena and
  memory patterns off. Rust used `ort` 2.0.0-rc.15 and PyO3 0.30.1 with
  the wheel's dynamic library. Python used its separate Python extension.
  These builds may differ internally.
- Cold time is the median of five fresh processes, from launch through
  imports, loading local weights and returning one padded embedding.
  The four runtimes rotated starting order and shared a warm OS file cache.
- After one embedding and the queries, alternate Rich and cgr groups of
  64. Divide 192 by the sum of each corpus's three elapsed times. Include
  tokenization, inference and conversion to Python lists. Synchronize MPS
  after weight upload and each group. Exclude graph building, embedding
  caches, stores and writing results. Single runs tokenize first to find
  each length and then encode that snippet again at that width.

As a packaging check I also tried the static ONNX Runtime 1.31.0 build
provided by `ort`, linked with Apple's Clang runtime. The stripped wheel
took 8.6 MiB (21.7 MiB unpacked). Its five fresh starts took 6.39, 5.05,
5.52, 6.65 and 4.69 seconds. It hit the same swap guard on the first full
batch, so it contributes no throughput or ranking results.

<details>
<summary>Elapsed seconds per run</summary>

| Runtime | Fresh processes | Rich groups of 64 | cgr groups of 64 |
| --- | --- | --- | --- |
| PyTorch CPU | 5.49, 4.53, 4.60, 4.81, 3.01 | 55.11, 51.04, 44.40 | 65.53, 50.65, 47.67 |
| PyTorch MPS | 4.57, 4.69, 3.62, 3.93, 3.67 | 6.12, 33.85, 34.54 | 25.68, 30.04, 37.15 |
| Python ONNX Runtime | 1.43, 1.31, 1.18, 1.08, 1.09 | 94.56, 91.70, 81.39 | 116.04, 94.76, 70.87 |
| Rust ONNX Runtime (single) | 4.52, 3.86, 3.91, 3.95, 4.13 | 23.59, 37.98, 59.76 | 40.56, 49.63, 57.34 |
| PyTorch CPU (single) | — | 5.74, 7.82, 7.14 | 8.59, 7.66, 7.31 |
| Python ONNX Runtime (single) | — | 10.99, 13.49, 11.59 | 16.49, 16.61, 15.80 |

</details>
