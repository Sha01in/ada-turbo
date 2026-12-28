# Reproduce the experiments

Run commands from the repository root. Use [the measured results](RESULTS.md) to check the workload and compare machines. No command below downloads a checkpoint. The Python environment setup downloads packages.

## CPU replay

The default path needs Python 3.10+, GNU Make and a C++20 compiler on Linux or WSL2. It generates a Python fixture, encodes each UTF-8 byte as a token ID and tests four kinds of edits with different prompt views.

```sh
make check
make bench
```

`results/cpu.json` contains the executable digest, token counts and timings. To test Clang use `make -B check CXX=clang++`. Rebuild with `-B` when changing the compiler or its flags. The command-line tests run on the optimized executable. The C++ tests also run without optimization.

For a native Windows run, open x64 Developer PowerShell with the Visual Studio C++ build tools.

```powershell
.\tools\check-windows.ps1 -MSVC
python.exe benchmarks\cpu.py build\windows\ada-msvc.exe
```

Native Windows reports wall time and returns `null` for the CPU and RSS counters that require Unix `getrusage`. MinGW-w64 users compiling `src/replay.cpp` directly should add `-municode` for the wide Windows entry point.

### Optional FTLC comparison

We tested the [FTLC fork at `162aadb`](https://github.com/Sha01in/ftlc/commit/162aadb4647be4fbc64a5fd50b21e509e1c06920). It corrects a [nested field initializer error](https://github.com/rysana-os/ftlc/issues/464) in the unpatched 0.4.25 compiler. Both builds report the same version. Use that revision or a compiler with the fix.

On Linux the Makefile looks for `../ftlc/build/x64-linux/ftlc`, then `ftlc` on PATH. Set `FTLC` to select another executable. `JOBS` sets the number of FTLC threads per invocation and defaults to two.

```sh
make check-ftlc
make bench-compare
```

The comparison checks both binaries against the same inputs and writes `results/cpu-compare.json`. To reproduce the historical GCC target on a Haswell-compatible CPU, run `make -B bench-compare CXXFLAGS=-march=haswell`. Standard builds use the compiler's default architecture.

On Windows, `.\tools\check-windows.ps1` uses `FTLC`, an adjacent `..\ftlc\build\x64-windows\ftlc.exe` or `ftlc.exe` on PATH. Use `-Compiler` for an explicit FTLC path. Run the following after building both Windows executables.

```powershell
python.exe benchmarks\cpu.py build\windows\ada-ftlc.exe build\windows\ada-msvc.exe
```

## CUDA environment

The tested environment was x86-64 Linux under WSL2 with an NVIDIA RTX 4070 Ti, PyTorch 2.6.0+cu124 and NVRTC 12.4. Use an existing CUDA-enabled environment or create a separate one with Python 3.10–3.12. The pinned packages are for reproducing this experiment. They require several GiB of disk space. Install a compatible NVIDIA driver on the host first.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-gpu.txt
python3 -c 'import torch; print(torch.__version__, torch.cuda.get_device_capability())'
```

The device capability must be `(8, 9)`. The kernel is compiled by NVRTC at runtime. The matched PyTorch INT4 comparison uses private operators whose availability and packing layout can change between versions.

```sh
make check-gpu
make check-verify
make bench-gpu
make bench-verify
```

`check-verify` uses the default C++ compiler. Use `make check-verify-ftlc` to exercise the same synthetic target with FTLC. The two benchmarks write `results/gpu.json` and `results/verify.json`. They time projections only. For independent process medians, run the following in Bash.

```bash
mkdir -p results
for run in 1 2 3; do
    python3 benchmarks/gpu.py > "results/vector-$run.json" || exit 1
    python3 benchmarks/gpu.py --positions 1 4 8 16 17 > "results/matrix-$run.json" || exit 1
done
python3 benchmarks/summarize.py gpu results/vector-{1,2,3}.json > results/vector-summary.json
python3 benchmarks/summarize.py gpu results/matrix-{1,2,3}.json > results/matrix-summary.json
```

The [summary tool](summarize.py) recomputes medians from raw CUDA-event samples. It pairs times within each process and rejects incompatible kernel hashes, shapes and run settings. Vector reports include both reused and rotating weights. Matrix summaries use the rotating cases. Record the driver, machine load and power settings separately.

### Draft acceptance crossover

Run `make bench-crossover` for one complete sweep in `results/crossover.json`. For five separate processes, use Bash in the same CUDA environment.

```bash
mkdir -p results
for run in 1 2 3 4 5; do
    OMP_NUM_THREADS=2 python3 benchmarks/crossover.py > "results/crossover-$run.json" || exit 1
done
python3 benchmarks/summarize.py crossover results/crossover-{1,2,3,4,5}.json > results/crossover-summary.json
```

The [benchmark](crossover.py) uses a synthetic target. It looks up the previous token's embedding, applies one packed INT4 output projection and picks the highest score. For each draft width it tests every possible number of matching tokens, from an immediate rejection through full acceptance. It changes the first rejected ID in a precomputed greedy sequence. With `a` matches, both paths must commit the same `a + 1` tokens, including a correction or a bonus.

- The serial graphs run exactly `a + 1` dependent lookups, projections and argmax operations, using either vectors or one-row matrices. Each prediction supplies the next input on the GPU.
- The verification graph reads the starting ID and a supplied draft, projects all positions together and calls [`verify_greedy`](../python/ada_turbo/verify.py). A seven-token draft fills an eight-position tile with its bonus row. An eight-token draft needs a second tile. The same boundary occurs at 15 and 16.
- Each graph processes four starting IDs in sequence. Times are per starting ID. After timing, the harness overwrites the outputs and checks a fresh replay against an independently stepped reference, including committed lengths and padding. The summary checks that the reference IDs agree across processes.

In each shape, array index `a` is the count of accepted draft tokens. The summary divides the faster serial median by the verification median within each process. Ratios above one favor verification. `first_consistent_win` is the smallest `a` that wins in every process at that count and all larger counts through the width. A tie counts as a loss and `null` means there was no such prefix.

The timer excludes draft generation, host transfers, attention, state maintenance and model loading. These measurements cannot predict an end-to-end language model speedup.

### Tensor layout and verification

The [binding](../python/ada_turbo/cuda.py) runs on the current stream and requires contiguous, detached tensors on the device where the module was created. Supply separate output storage. Keep the module and buffers alive through CUDA graph replay.

| Tensor | Shape | Storage |
| --- | --- | --- |
| `weights` | rows × (columns / 2) | uint8, low nibble first, signed value = nibble − 8 |
| `scales` | rows × (columns / 128) | One scale per group, same type as `x` |
| `x` | columns or positions × columns | FP16 or BF16 |
| `out` | rows or positions × rows | Same type and rank as `x` |

All dimensions must be positive and the column count must be divisible by 128. Vector inputs require 8-byte alignment for `x` and 2-byte alignment for weights. Matrix inputs require 16-byte alignment for both. Matrix kernels process tiles of 8, 16 or 24 positions, masking the tail. Both paths accumulate in FP32 and round to the input type. Use the matrix path even at one position when checking batch invariance.

[`verify_greedy`](../python/ada_turbo/verify.py) takes a draft of `n` token IDs and an `(n + 1) × vocabulary` matrix of causal logits. Row `i` predicts the next token after the accepted history and `draft[:i]`. The last row supplies a bonus prediction. The result is a vector padded with −1 and a scalar committed length on the input device. It commits through the first correction, the bonus token or the specified EOS. The caller manages cache rollback, generation limits and additional stop conditions.

## Live Gemma 4 E4B

Build the [optional llama.cpp server](../integrations/llama.cpp/README.md) first. The build downloads the pinned llama.cpp source. The benchmark uses existing local GGUF files for the [Gemma 4 E4B IT Q4_K_M target and Q8_0 assistant](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/tree/bfc15c382204943c3a8fff0c750b94ae2364d7a3). Keep the assistant in its `MTP` subdirectory or pass its actual location.

```powershell
$server = 'build/ada-server/bin/llama-server.exe'
$snapshot = './models'
$model = Join-Path $snapshot 'gemma-4-E4B-it-Q4_K_M.gguf'
$assistant = Join-Path $snapshot 'MTP/mtp-gemma-4-E4B-it-Q8_0.gguf'
python.exe benchmarks/gemma.py --server $server --model $model --assistant $assistant --rounds 5 --hybrid --output results/gemma.json
```

On Linux, set `snapshot` to the directory containing the local GGUF files.

```sh
snapshot=./models
python3 benchmarks/gemma.py --server build/ada-server/bin/llama-server \
    --model "$snapshot/gemma-4-E4B-it-Q4_K_M.gguf" --assistant "$snapshot/MTP/mtp-gemma-4-E4B-it-Q8_0.gguf" \
    --rounds 5 --hybrid --output results/gemma.json
```

With a llama.cpp model cache, set `$snapshot` to the local directory ending in `models--unsloth--gemma-4-E4B-it-GGUF/snapshots/bfc15c382204943c3a8fff0c750b94ae2364d7a3`. Check the server logs for the GPU name and the number of layers offloaded. A CPU run can pass the correctness checks.

The [harness](gemma.py) starts one authenticated, offline loopback server at a time. Every mode uses the same binary by default. To check against a separate upstream build, add `--stock-server` with the path to its executable. Only greedy decoding uses that executable. The report identifies each executable by name and SHA-256 and hashes adjacent llama.cpp and ggml libraries when present. These hashes describe files on disk. The loader may use libraries from elsewhere. The separate `source_sha256` field describes the current checkout.

| Mode | Proposal source |
| --- | --- |
| `none` | Standard greedy decoding |
| `ngram-simple` | llama.cpp four-token lookup, up to 16 tokens |
| `draft-mtp` | Gemma assistant, up to three tokens |
| `ada-turbo` | Raw and JSON-escaped prompt views, up to 16 tokens by default. Adjust with `--ada-width` |
| `ada-turbo,draft-mtp` | Optional `--hybrid` run. Try the assistant on a prompt miss |

The baseline renders the three generated edit prompts once using the model template with thinking disabled. All modes receive those same token IDs, including the initial special token. Every request uses a 4,096-token slot, Flash Attention, full sliding-window cache, temperature zero, seed 771, no prompt reuse and a 300-token generation limit. Each server warms up on every edit before timed rounds rotate the task order.

To check for timing drift, repeat the command with `--reverse` and a different output file. This runs the timed modes in reverse order. A separate greedy pass collects reference IDs first. That pass appears under `reference` and is excluded from the timing summaries. The measured baseline starts a fresh server and must reproduce the same IDs.

The report separates server startup, warmups and timed requests. Wall time covers the local `/completion` round trip, including prefill, drafting, target verification and response parsing. Template rendering and initial tokenization are outside the timer. Decode rates come from llama.cpp. Acceptance is total accepted draft tokens divided by total proposed tokens for that edit across measured rounds. Hybrid counts combine both drafters. To confirm that both proposed tokens, check for positive `#gen tokens` in the hybrid server's separate `statistics` lines for `ada-turbo` and `draft-mtp`.

The harness verifies parsed JSON, natural stops, full prompt evaluation and exact generated IDs through the stop token against the first greedy response for each edit. It fails if a speculative mode never drafts during timed requests. Reports include token sequence hashes and the first differing position on a mismatch. They omit prompt IDs, response text and local directories. Keep raw server logs private.

The benchmark uses a 512-token batch, leaving room for `--ada-width` from 1 to 511. To check [server limits](../integrations/llama.cpp/README.md#run-the-server) separately, use the same three paths.

```powershell
python.exe tests/test_gemma_limits.py --server $server --model $model --assistant $assistant
```

This optional test generates fresh greedy references, then checks the exact 12-token prefix at a fixed context limit with Ada alone and with MTP fallback. It also checks that a 33-token batch is rejected for two slots with a maximum draft of 16, and that both slots complete the rewrite at the 34-token minimum.

## Local Inkling checks

This optional benchmark needs a local [llama.cpp build with Inkling support](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) and a GGUF you already have permission to use. We used the text model [Inkling 2 Mini UD-IQ2_XXS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) with CUDA 13.5. The recorded build understands `inkling2_loop`, `--load-mode none` and `--reasoning-effort minimal`. Other builds may use different options.

The PowerShell example assumes `llama-server.exe` is on PATH. Set `$model` to the path of your existing GGUF. A named `.gguf` symlink to a cache blob also works.

```powershell
$model = '.\models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
```

If you have set `LLAMA_CACHE` to the root of your populated llama.cpp cache, you can look up the same file instead.

```powershell
$repo = Join-Path $env:LLAMA_CACHE 'models--unsloth--Inkling-2-Mini-GGUF'
$revision = (Get-Content -Raw -LiteralPath "$repo\refs\main").Trim()
$model = "$repo\snapshots\$revision\Inkling-2-Mini-UD-IQ2_XXS.gguf"
```

Use the replay binary you built or omit `--replay` and its path to run just the model checks.

```powershell
$server = (Get-Command llama-server.exe).Source
$opts = @('--server', $server, '--model', $model, '--replay', 'build\windows\ada-msvc.exe')
python.exe benchmarks\inkling.py @opts --output results\stock.json
python.exe benchmarks\inkling.py @opts --ngram --output results\ngram.json
python.exe benchmarks\summarize.py inkling results\stock.json results\ngram.json
```

The [harness](inkling.py) hashes the local file, starts an authenticated offline server on loopback with one 4,096-token slot, checks an arithmetic warmup and repeats three edits three times. It checks parsed JSON and natural stops, never executes generated code and stops the process it launched. `--ngram` enables llama.cpp's own `ngram-simple` mode with a four-token lookup and a 16-token draft.

Optional replay retokenizes the source, JSON rendering and visible response separately with special tokens disabled. Boundaries can differ from the generated token stream. The paired summary requires correct, uncached responses with consistent visible answers and counts within each mode. Keep the individual reports when answers vary. Server logs may include local paths. Inspect them before sharing.

## Recorded data

[baseline.json](baseline.json), [verification.json](verification.json) and [crossover.json](crossover.json) identify the source commits used to collect the measurements. Their hashes describe those revisions. The files combine measured fields with manually recorded context such as driver versions, the checkpoint revision, loader diagnostics and separate memory samples. The summary tool never infers those fields.
