# Live prompt drafts in llama.cpp

This optional build adds `--spec-type ada-turbo` to [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/tree/7b923e60af99239b876f33c192b736623ab573cf). It leaves the system installation alone. The [build](CMakeLists.txt) fetches a pinned source archive, checks its SHA-256 digest and applies the [registration patch](register.patch) in the build directory. The patch contains context from llama.cpp under [its MIT license](LICENSE.llama.cpp).

## Build on Windows

Run from the Ada Turbo root in x64 Developer PowerShell with MSVC, Git, CMake 3.24+ and Ninja. On either platform, use a fresh build directory when the registration patch changes. CMake checks the extracted source against the current patch.

To use a previously downloaded copy of the pinned archive, add `"-DADA_LLAMA_ARCHIVE=build/llama-b13368.tar.gz"` to the configure command. Keep the quotes around the whole argument so PowerShell passes the file extension intact. Supply an archive file using an absolute path or a path relative to the Ada Turbo root. Directories are rejected because CMake skips archive checksum verification for them.

The tested Windows build reused the CUDA 13.5 backend and runtime libraries from the official [b13368 Windows x64 CUDA release](https://github.com/ggml-org/llama.cpp/releases/tag/b13368). Put the server release and its matching CUDA runtime in the same directory. If `llama-server.exe` is outside your search path, replace the first line with `$release = 'path/to/release'`. For a CPU-only build, skip that line and the DLL copy loop, and omit `-DGGML_BACKEND_DL=ON`.

```powershell
$release = Split-Path (Get-Command llama-server.exe).Source
cmake -S integrations/llama.cpp -B build/ada-server -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON
cmake --build build/ada-server --target llama-server --parallel 4
$bin = 'build/ada-server/bin'
foreach ($file in 'ggml-cuda.dll', 'cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll') {
    Copy-Item -LiteralPath (Join-Path $release $file) -Destination $bin
}
$server = Join-Path $bin 'llama-server.exe'
& $server --version
& $server --list-devices
```

Check that the version includes `7b923e60a-ada` and that the device list includes the intended GPU. Keep the locally built server and core libraries together. Mixing core DLLs or backends from different releases can cause crashes.

## Build on Linux

For a CPU build, use a C++20 compiler, Git, CMake 3.24+ and Ninja.

```sh
cmake -S integrations/llama.cpp -B build/ada-server -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF
cmake --build build/ada-server --target llama-server --parallel 4
build/ada-server/bin/llama-server --help | grep ada-turbo
```

To compile the CUDA backend from source for the RTX 4070 Ti, configure a separate build with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89` and a compatible CUDA toolkit.

## Run the server

For an automated comparison, follow the [Gemma benchmark](../../benchmarks/README.md#live-gemma-4-e4b). The benchmark starts and stops its own servers. For interactive use, set `$model` to the local target GGUF and set `LLAMA_API_KEY` in your environment before launching the server.

```powershell
& $server -m $model --offline --no-mmproj --no-ui --host 127.0.0.1 -np 1 -c 4096 -ngl 99 -fa on --swa-full --no-context-shift --reasoning off --spec-type ada-turbo --spec-ada-n-max 16
```

The prompt matcher needs only the target model. To try both drafters, set `$assistant` to the matching MTP GGUF and replace the speculative arguments with `--spec-type 'ada-turbo,draft-mtp' --spec-ada-n-max 16 -md $assistant --spec-draft-n-max 3`. The assistant runs when the matcher returns no draft. After a rejection llama.cpp commits the verified prefix and the target correction before the next lookup.

When Ada Turbo is enabled, each slot needs room in the logical batch for the sampled token and the longest enabled draft. Set `-b` to at least `slots × (1 + maximum draft length)`. For example, two slots with Ada width 16 and MTP width 3 need at least 34 tokens. The server rejects smaller effective batches at startup. With context shifting disabled, it checks the context limit as it emits each verified token.

## How it works

The [adapter](ada-draft.hpp) builds a [PromptIndex](../../include/ada_turbo/prompt_index.hpp) for each slot when its prompt finishes evaluation. It detokenizes the text and tokenizes the raw and JSON-escaped renderings separately with special-token parsing disabled. Every lookup uses at most 64 generated IDs including the last sampled ID. Reusing a slot replaces its index. The index never learns from an unverified draft.

llama.cpp owns sampling, batched target verification, token limits and cache rollback. The standalone W4A16 kernel is outside this path. This experiment targets text-only requests, greedy decoding and a fixed context. Test other models, samplers, long contexts and server versions separately.
