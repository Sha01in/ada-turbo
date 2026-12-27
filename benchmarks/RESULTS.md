# Local baseline on 27 December 2026

These measurements cover one shared Windows desktop with Ubuntu under WSL2, an Intel Core i9-9900K and an RTX 4070 Ti. Other applications were active. GPU clocks and power were unconstrained. The [data file](baseline.json) includes compiler and kernel identities, timing samples summarized per process, resource use and numerical error.

## Prompt replay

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
| FTLC 0.4.25 with the local fix | 351 µs | 1,208 µs |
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

No checkpoint, language-model generation, throughput or quality result follows from these numbers.
