# Ada Turbo

Local experiments for the GeForce RTX 4070 Ti and other compute capability 8.9 cards. A CPU tool proposes continuations from the prompt. An Ada Tensor Core kernel evaluates several positions together using packed 4-bit weights. The default tests use generated fixtures. An optional llama.cpp benchmark checks a local Inkling checkpoint and replays its visible answers through the CPU tool. No benchmark downloads a model.

## Start here

On Windows, run the CPU tests from PowerShell.

```powershell
.\tools\check-windows.ps1
```

This uses Python 3.10 or later and the FTLC compiler in the adjacent checkout at `..\ftlc\build\x64-windows\ftlc.exe`. Set `FTLC` or pass `-Compiler` to choose another executable. The script also looks for `ftlc.exe` on PATH. The native tool is written to `build\windows\ada-ftlc.exe`.

On Linux or Ubuntu under WSL2, use GNU Make, Python 3.10 or later, a C++20 compiler and FTLC. With the two checkouts side by side, run the following commands.

```sh
make check
make bench
```

Set `FTLC=/path/to/ftlc` if the compiler is outside `../ftlc/build/x64-linux`. Use `make check-gcc` for a GCC-only build. The comparison targets x86-64 Haswell or newer. Each FTLC invocation uses two threads by default. Set `JOBS` to change that budget.

Use the patched [Windows branch](https://github.com/Sha01in/ftlc/tree/windows-x64-improvements) with the local field-initializer fix in commit `162aadb`, or a compiler containing the same fix. Stock 0.4.25 misclassifies nested types whose default member initializers reference a private constant. The patched binary reports the same version.

## Try a proposal

A file ending in `.ids` contains little-endian unsigned 32-bit token IDs without a header. Each view is tokenized separately. Here the encoder uses one UTF-8 byte per ID so the example runs without dependencies. A model integration should supply its own encoder with special tokens disabled and verify every proposed token.

```sh
PYTHONPATH=python python3 - <<'PY'
from pathlib import Path
from ada_turbo import write_ids, write_views

root = Path("build/example")
write_views(root, 'print("hello")\nnext_line()\n', str.encode, "json")
write_ids(root / "prefix.ids", b'print(\\"hello\\")\\n')
PY
build/linux/ada-ftlc --predict build/example/prefix.ids build/example/raw.ids build/example/json.ids
```

The result names the zero-based view, the matched suffix length and up to 16 proposed IDs. A miss returns an empty draft and a null view. With no `--predict` flag, the first file instead holds a complete reference answer for offline replay.

- `raw` indexes the source alone. Use it for verbatim text.
- `json` adds escaped JSON string contents without surrounding quotes.
- `diff` adds individual views for unchanged, deleted and added lines.
- `all` builds all five views. This costs more memory and indexing time.

The [C++ header](include/ada_turbo/prompt_index.hpp) exposes `PromptIndex` for repeated in-process requests. It indexes four-token anchors, checks up to 64 candidates per view, and verifies matches against the original tokens up to 64 tokens back by default. Ties prefer the first view and the newest occurrence. A bounded search can miss a longer match. The returned span borrows the index's storage. Keep the index alive while using it. No prompt data is shared between indexes.

## Run the Ada kernel

Use Linux or WSL2 with an Ada GPU, a compatible NVIDIA driver, CUDA-enabled PyTorch and NVIDIA's NVRTC library. The tested environment used PyTorch 2.6.0+cu124 and NVRTC 12.4. The matched INT4 benchmark uses private PyTorch operators that may vary by release.

```sh
make check-gpu
make check-verify
make bench-gpu
make bench-verify
```

The [Python binding](python/ada_turbo/cuda.py) compiles [the kernel](cuda/w4a16.cu) at runtime for `sm_89`. Use `with W4A16(Path("cuda/w4a16.cu")) as op:` and call `op(weights, scales, x, out)` on the active CUDA device. Keep the module and tensors alive through all graph replays. The kernel supports inference only. FTLC builds the standalone CPU program and has no CUDA or PyTorch linking role.

| Tensor | Shape | Storage |
| --- | --- | --- |
| weights | rows × (columns / 2) | uint8, low nibble first, signed value = nibble − 8 |
| scales | rows × (columns / 128) | One value for each group of 128 consecutive weights |
| x | columns or positions × columns | FP16 or BF16 |
| out | rows or positions × rows | Same type and rank as x, separate storage |

Scales and activations have the same type. Use contiguous tensors and a positive column count divisible by 128. The vector path requires 8-byte alignment for x and 2-byte alignment for packed weights. The matrix path requires 16-byte alignment for both. It uses tiles of 8, 16 or 24 positions, including a masked final tile. Both paths accumulate in FP32 and round the output to the activation type. Checkpoint layouts such as AWQ, GPTQ and GGUF require explicit conversion before use.

For greedy verification, pass a vector of draft IDs and a matrix of causal logits to [`verify_greedy`](python/ada_turbo/verify.py). Row `i` predicts the next token after the accepted history and the first `i` draft IDs. Include one extra row for the bonus prediction. The function returns token IDs padded with −1 and a scalar committed length on the same device. It commits through the first correction, the bonus token or the specified EOS. The caller manages the generation budget, additional stop conditions and cache rollback. Use the matrix path even for a single position when comparing batched results. Changing precision or accumulation order can change greedy choices.

`make check-verify` connects a real FTLC proposal to a generated byte transition table on the GPU. `make bench-verify` measures the projections for 1, 4, 8, 16 and 17 positions. It excludes the proposer, greedy selection and serving overhead.

## Test Inkling locally on Windows

Use an already cached Inkling 2 Mini GGUF on D: and a CUDA build of llama.cpp with `inkling2_loop` support. These paths match the tested installation. For an interactive session in PowerShell, run the following.

```powershell
$env:LLAMA_CACHE = 'D:\Models\llama.cpp'
& 'E:\llama.cpp\llama-cli.exe' --offline -hf 'unsloth/Inkling-2-Mini-GGUF:IQ2_XXS' `
    --no-mmproj -c 4096 -ngl 99 -fa on -b 512 -ub 256 --load-mode none --reasoning-effort minimal
```

To repeat the coding checks, run the Windows CPU checks first to build the optional replay tool. The benchmark requires the local GGUF path and checks that the resolved file is on D: under Windows.

```powershell
$env:LLAMA_CACHE = 'D:\Models\llama.cpp'
$repo = Join-Path $env:LLAMA_CACHE 'models--unsloth--Inkling-2-Mini-GGUF'
$revision = (Get-Content -Raw -LiteralPath "$repo\refs\main").Trim()
$model = "$repo\snapshots\$revision\Inkling-2-Mini-UD-IQ2_XXS.gguf"
python.exe .\benchmarks\inkling.py --server 'E:\llama.cpp\llama-server.exe' `
    --model $model --replay .\build\windows\ada-ftlc.exe --output results\inkling\stock.json
```

The [benchmark](benchmarks/inkling.py) hashes the GGUF, starts a private, authenticated loopback server in offline mode, checks a warmup and repeats three coding edits three times. It compares parsed JSON values, requires a natural stop and never executes the generated code. It stops its own server on exit. Omit `--replay` to run with just Python and llama.cpp. Add `--ngram` and choose a different output file to test llama.cpp’s built-in n-gram speculation.

Replay independently tokenizes the source, its JSON-escaped form and each visible answer with the loaded model’s tokenizer, with special tokens disabled. The resulting counts exclude reasoning and may differ from the original sampling boundaries. Neither the FTLC matcher nor the custom CUDA kernel participates in live decoding.

## Measurements

See the [recorded results](benchmarks/RESULTS.md), [original baseline](benchmarks/baseline.json) and [verification measurements](benchmarks/verification.json). Local benchmark outputs live under `results/`. The live edits are small functional checks. They do not measure general coding quality.

[Blackwell Turbo](https://github.com/qazi0/blackwell-turbo) inspired the format-aware prompt experiments. The benchmark fixtures and implementations here are independent. No Blackwell Turbo source, benchmark files or model weights are bundled.
