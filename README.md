# Ada Turbo

Local experiments for the GeForce RTX 4070 Ti and other compute capability 8.9 cards. The CPU tool proposes continuations of text already in a prompt. The CUDA kernel evaluates one matrix-vector product with packed 4-bit weights. Both run independently, using generated fixtures. No command downloads a model or starts a server.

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
make bench-gpu
```

The [Python binding](python/ada_turbo/cuda.py) compiles [the kernel](cuda/w4a16.cu) at runtime for `sm_89`. Use `with W4A16(Path("cuda/w4a16.cu")) as op:` and call `op(weights, scales, x, out)` on the active CUDA device. Keep the module and tensors alive through all graph replays. The kernel supports inference only. FTLC builds the standalone CPU program and has no CUDA or PyTorch linking role.

| Tensor | Shape | Storage |
| --- | --- | --- |
| weights | rows × (columns / 2) | uint8, low nibble first, signed value = nibble − 8 |
| scales | rows × (columns / 128) | One value for each group of 128 consecutive weights |
| x | columns | FP16 or BF16 |
| out | rows | Same type as x, separate storage |

Scales and activations have the same type. All inputs are contiguous, with 8-byte alignment for the vector and 2-byte alignment for packed weights. The kernel accumulates in FP32. Checkpoint layouts such as AWQ, GPTQ and GGUF require an explicit conversion before use.

## Measurements

See the [recorded baseline](benchmarks/RESULTS.md) and [machine-readable data](benchmarks/baseline.json). New local runs write `results/cpu.json` and `results/gpu.json`. Treat the results as microbenchmarks. No end-to-end model, serving engine, tokenizer or tool-call quality was evaluated.

[Blackwell Turbo](https://github.com/qazi0/blackwell-turbo) inspired the format-aware prompt experiments. The benchmark fixtures and implementations here are independent. No Blackwell Turbo source, benchmark files or model weights are bundled.
