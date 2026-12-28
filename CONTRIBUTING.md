# Contributing to Ada Turbo

You can work on the CPU matcher, Python helpers and benchmark reports without a GPU, FTLC or a local language model. Start with the [matcher example](README.md#try-the-matcher).

## Test a change

Run the checks that exercise your change. Include what you ran and what you could not verify in the pull request. The [benchmark guide](benchmarks/README.md) lists dependencies, compiler options and commands.

| Area | Checks |
| --- | --- |
| CPU index, token files, prompt views or CLI | `make check` on Linux or WSL2, or `.\tools\check-windows.ps1 -MSVC` in x64 Developer PowerShell |
| Python benchmark helpers | `python3 tests/test_benchmarks.py` |
| FTLC compatibility | `make check-ftlc` or `.\tools\check-windows.ps1` with FTLC |
| CUDA projection or Python binding | `make check-gpu` on an `sm_89` GPU |
| Greedy verification and native proposals | `make check-verify` or `make check-verify-ftlc` |
| Draft acceptance benchmark | `python3 tests/test_benchmarks.py` and [`make bench-crossover`](benchmarks/README.md#draft-acceptance-crossover) on an `sm_89` GPU |
| Live prompt drafts | Run the model-free Python checks and [build the pinned server](integrations/llama.cpp/README.md). With both local GGUFs, run the [Gemma comparison and limit tests](benchmarks/README.md#live-gemma-4-e4b). |
| Inkling integration | Run the model-free Python checks first. A [local server check](benchmarks/README.md#local-inkling-checks) is optional. |

The CPU suite compares the bounded matcher with an exhaustive reference on 5,000 generated cases at two optimization levels. The CLI tests cover formatting, file handling and the full token ID range. CUDA tests check layout and numerical error against independent references, batch invariance, buffer boundaries and CUDA graph replay. Verification tests use a synthetic causal target.

For a bug report, include a minimal generated example, expected and observed behavior, the exact command, OS, compiler and commit. For GPU issues also include the card, driver, CUDA, NVRTC and PyTorch versions.

## Report performance

- Explain the workload and what the timer includes. Distinguish offline replay steps, isolated projection time and complete model requests. Identify the installed or patched llama.cpp build and the active drafters.
- Record compiler flags, hardware, versions, warmups, repetition counts and whether other applications were active. Use the same inputs when comparing implementations.
- Report medians from multiple runs. Pair comparisons within a process before aggregating. Include correctness checks, numerical error, slowdowns and inconclusive outcomes.
- Keep raw output under `results/`. Update [recorded results](benchmarks/RESULTS.md) only when the measurements, source revision and reproduction commands are available.

## Protect local data

Use generated fixtures for default checks. Keep model weights, tokenizer caches, prompt IDs, local paths, server logs and credentials out of commits and public reports. Inspect any output before sharing it. For a model check, a public checkpoint identifier, size, digest and aggregate counts are usually enough.

Keep the optional server offline, authenticated and bound to loopback. Preserve the separation between the CPU tools, CUDA stack and model benchmark. Document changes to CLI flags, tensor layouts and measurement methods. For external code or data, include its provenance and confirm compatible redistribution terms.
