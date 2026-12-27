# RTX 4070 Ti measurements on 27 December 2026

These measurements cover one shared Windows desktop with Ubuntu under WSL2, an Intel Core i9-9900K and an RTX 4070 Ti. Other applications were active. GPU clocks and power were unconstrained. The [original baseline](baseline.json) at [`c86cc7c`](https://github.com/Sha01in/ada-turbo/tree/c86cc7cdf25d37d137d3b22db6b6aaf61f990a41) covers the byte replay and vector tests. The [follow-up data](verification.json) at [`590ff11`](https://github.com/Sha01in/ada-turbo/tree/590ff11b94db3494eedc3a8fea89c5a0b4a5eed1) covers the matrix tests, live Inkling edits and replay using the checkpoint’s tokenizer. See the [reproduction guide](README.md) for commands.

## Live Inkling 2 Mini on Windows

The [offline coding checks](README.md#local-inkling-checks) used the 7.90 GiB Unsloth UD-IQ2_XXS file with llama.cpp b13368 (7b923e60a), CUDA 13.5, a 4,096-token context, one slot, Flash Attention, batch 512, microbatch 256 and minimal reasoning. The loader identified a 26.07B-parameter `inkling2_loop` model with several different tensor formats. That layout is incompatible with the group-128 kernel tested below.

All 49 layers were offloaded. The loader reported 7,847.07 MiB of CUDA model buffers, 234.65 MiB of host model buffers, 328 MiB of CUDA KV buffers and 3.66 MiB of recurrent state. Two initial smoke runs sampled a peak **system-wide** GPU usage of 10,673 MiB with a minimum of 1,322 MiB free. This includes desktop use. Startup times varied with filesystem cache and other activity.

The benchmark ran once per mode, with a separate arithmetic warmup and three repetitions of each edit. Each request used temperature zero, seed 771 and a 1,024-token limit. No prompt tokens were reused. All 18 coding responses matched both expected strings after JSON parsing. Both controls and all edits stopped naturally. The tokenizer warned that `special_eos_id is not in special_eog_ids`, then listed 200006 as both EOS and EOG. The tests cover these prompts only.

| Edit | Prompt tokens | Standard wall time | Standard decode | N-gram wall time | N-gram decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fix a loop boundary | 125 | 1.94 s | 94.1 tok/s | 3.23 s | 52.9 tok/s |
| Rename one dictionary item | 2,169 | 4.35 s | 91.0 tok/s | 5.41 s | 65.8 tok/s |
| Rewrite a function | 148 | 6.40 s | 95.1 tok/s | 5.80 s | 83.3 tok/s |

Times and rates are medians of three observations. Wall time includes prompt processing and response delivery. The server’s decode rate includes reasoning tokens and excludes prompt processing. The n-gram option was llama.cpp’s own `ngram-simple` with a four-token lookup and a 16-token draft. The two modes produced identical visible answers. Their total generation lengths matched on the loop (160) and dictionary (265). The rewrite took 583 generated tokens in standard mode and 460 with n-grams, so its lower wall time does not establish faster decoding. Leave speculation off for this workload.

### Offline replay with the Inkling tokenizer

The FTLC-built program received each completed visible answer retokenized separately from the source, using llama.cpp’s `/tokenize` with special tokens disabled. Each step checked up to 16 proposed IDs and committed a reference token when available. Replaying with both the source and its escaped JSON rendering reduced steps for edits containing escaped quotes and newlines.

| Edit | Visible IDs | Raw steps | Raw + JSON steps | Accepted IDs with both views |
| --- | ---: | ---: | ---: | ---: |
| Loop | 42 | 25 | 25 | 17 |
| Dictionary | 63 | 61 | 32 | 31 |
| Rewrite | 207 | 193 | 39 | 168 |

These counts describe visible text only. Retokenization may change token boundaries. Measuring a live speedup would require verifying the drafts during decoding, including the cost of maintaining the model’s recurrent state. The FTLC matcher and Ada kernel ran separately from llama.cpp.

## Synthetic prompt replay with byte IDs

A deterministic 62,293-byte Python fixture supplied the prompt. The encoder maps each UTF-8 byte to one token ID. The proposer receives only the answer prefix already accepted. Each simulated step checks up to 16 suggested IDs, commits the matching run and adds a reference token if one remains. This measures opportunities to skip serial steps. It omits model cost, activation transfer and actual tokenization.

| Task | Output IDs | Steps with raw text | Steps with extra views | Extra views |
| --- | ---: | ---: | ---: | --- |
| JSON edit | 23,548 | 16,872 | 2,145 | JSON |
| Unified diff | 10,875 | 1,780 | 1,294 | Diff |
| Rewrite | 10,566 | 1,184 | 1,184 | All |
| Fresh code | 13,824 | 13,464 | 13,464 | All |

Choose views to match the output format. On this fixture the JSON view avoided 87.3% of the raw matcher’s simulated steps. Extra views added cost without reducing steps for fresh code or the rewrite.

FTLC and GCC agreed on every task, mode, proposal count and accepted count. Each executable built and replayed each case once for warmup and 21 times for measurement. The timed regions exclude file reads, input copying and process launch.

| JSON view with raw text | Median index construction | Median answer replay |
| --- | ---: | ---: |
| [FTLC 0.4.25 at `162aadb`](https://github.com/Sha01in/ftlc/commit/162aadb4647be4fbc64a5fd50b21e509e1c06920) | 351 µs | 1,208 µs |
| GCC 11.4 | 699 µs | 882 µs |

FTLC built this index faster. GCC scanned the answer faster. Across all ten cases per compiler the harness took 1.60 seconds of wall time and 1.41 seconds of CPU time. The largest native child reached 17.25 MiB RSS. The multi-process peak was not measured.

## Batch-one matrix-vector products

Both packed implementations used identical generated integer weights, group size 128, BF16 activations and exactly representable scales. PyTorch received its native packed layout and zero offsets. We compared each output to FP32 and checked small shapes against a separate CPU float64 oracle. The worst relative L2 error for the Ada kernel was below 0.00171 for BF16 and 0.000213 for FP16.

Three separate processes ran 60 CUDA-event samples per case, alternating launch order after six warmup rounds. Each graph used 8 or 15 launches. Rotating packed weights occupied at least 2.5 times the 48 MiB L2 cache. The table shows the median of three process medians for each implementation. The last column gives the range of paired PyTorch time divided by Ada time. Values above one favor Ada.

| Output rows × input columns | Ada INT4 / BF16 | PyTorch INT4 / BF16 | Paired ratio range |
| --- | ---: | ---: | ---: |
| 4,096 × 4,096 | 25.05 µs | 26.64 µs | 1.045–1.067 |
| 8,192 × 4,096 | 49.58 µs | 49.28 µs | 0.941–1.043 |
| 4,096 × 8,192 | 45.12 µs | 46.91 µs | 1.040–1.067 |

The middle shape changed winners across runs. Treat these small differences as exploratory. The dense FP16 and BF16 controls read more weight bytes and are recorded separately. PyTorch 2.6's packed operator requires BF16 here, so there is no matched PyTorch INT4 / FP16 result.

The timed graphs exclude quantization, packing, loading, host dispatch and compilation. Runtime module initialization took 290–339 ms. GPU benchmark bodies took 5.54–5.92 seconds of wall time and 5.30–5.57 seconds of CPU time per process, excluding Python imports. Peak PyTorch allocation was 916.3 MiB. Maximum process RSS was roughly 1.31 GiB. Neither figure measures total system GPU usage.

## Multi-position projections

The matrix benchmark uses the same hardware and weight generation method as the vector experiment. It evaluates up to 16 draft positions plus a bonus row. Three processes each timed 60 rounds per shape and dtype after six warmups. The results below use CUDA graphs that rotate through 8 or 15 matrices. Both implementations use the same BF16 inputs, signed INT4 values and scales. The single-position matrix path also uses Tensor Cores.

The PyTorch comparison uses `_convert_weight_to_int4pack` with `innerKTiles=8` and `_weight_int4pack_mm`. PyTorch produces a fresh output tensor during graph capture. The Ada path writes to a supplied buffer. Timings cover graph replay. The comparison is specific to this PyTorch operator and version.

| Output rows × input columns | Ada at 17 positions | PyTorch at 17 positions | Median paired ratio | Paired range |
| --- | ---: | ---: | ---: | ---: |
| 4,096 × 4,096 | 24.56 µs | 47.99 µs | 1.94× | 1.93–1.98× |
| 8,192 × 4,096 | 45.06 µs | 104.64 µs | 2.34× | 2.30–2.37× |
| 4,096 × 8,192 | 46.53 µs | 98.36 µs | 2.10× | 2.07–2.13× |

Each time is the median of three process medians. Ratios use PyTorch time divided by Ada time within each process before taking the median. The median ratios at one and four positions were 0.99–1.03×. At eight positions they were 1.05–1.11×. At 16 positions they were 1.71–2.08×. These are projection timings only. They exclude prompt lookup, attention, recurrent state, greedy verification, host dispatch, packing and model loading.

The largest relative L2 errors against FP32 were 0.001705 for BF16 and 0.000213 for FP16, rounded up. For the tested shapes, the matrix output was bitwise identical to evaluating one row at a time through the same matrix path. A separate test uses exact scores of 1 and 1 + 2⁻⁹. Rounding to BF16 ties them and changes the greedy choice compared with FP16. Numerical agreement at the tensor level alone cannot establish identical token choices.

The three benchmark bodies took 24.15–25.06 seconds of wall time and 23.79–24.66 seconds of CPU time each. Peak PyTorch allocation was 919.5 MiB and maximum process RSS was 1.37 GiB. No model ran during these measurements.
