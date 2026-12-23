# AscendRC Kit

[简体中文](README.zh-CN.md)

[![License](https://img.shields.io/github/license/xvyv99/ascendrc-kit?style=flat-square)](LICENSE)

**AscendRC Kit** is a lightweight Ascend C operator library for Ascend 310B devices in RC mode, bundled with an out-of-tree `ggml-ascendrc` backend plugin for [`llama.cpp`](https://github.com/ggml-org/llama.cpp).

> [!WARNING]
> AscendRC Kit is still experimental. Its API, operator behavior, and build process may change without backward compatibility.
> It has only been tested on **CANN 9.2.5** and **Orange Pi AI Pro 20T (Ascend 310B1)**. Other CANN versions and Ascend products (such as AI Pro 8T / 310B4) have not been validated and are not guaranteed to work.

> [!NOTE]
> The current version compiles `dav-m300` kernel `.o` binaries directly via `bisheng -x cce`, embeds them into the library, and loads/launches them at runtime via `rtDevBinaryRegister` / `rtKernelLaunch`. Neither `asc_opc` nor a `.run` custom operator package is required.

## Background

[`llama.cpp`](https://github.com/ggml-org/llama.cpp) already provides a `ggml-cann` backend, but it does not support Ascend 310B out of the box. Earlier CANN releases (e.g., 8.5.0) supported very few operators on 310B. With CANN 9.2.5, additional `aclnn` operators have been added, making 310B support in `ggml-cann` feasible (see [llama.cpp#35426](https://github.com/ggml-org/llama.cpp/pull/35426)), though it mostly just gets models running with modest performance.

That is why we created AscendRC Kit: it uses hand-written Ascend C kernels to push hardware performance on Ascend 310B1, and plugs directly into upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp).

<details>
<summary><code>ggml-cann</code> vs <code>AscendRC</code> reference (<code>llama-bench</code>, <code>-r 1</code>, <code>qwen3-0.6b-fp16.gguf</code>)</summary>

| model | size | params | backend | ngl | dev | test | t/s |
| :--- | ---: | ---: | :--- | ---: | :--- | ---: | ---: |
| qwen3 0.6B F16 | 1.40 GiB | 751.63 M | CANN | 0 | none | pp128 | 20.43 +/- 0.00 |
| qwen3 0.6B F16 | 1.40 GiB | 751.63 M | CANN | 0 | none | pp512 | 22.74 +/- 0.00 |
| qwen3 0.6B F16 | 1.40 GiB | 751.63 M | CANN | 0 | none | tg64 | 5.44 +/- 0.00 |
| qwen3 0.6B F16 | 1.40 GiB | 751.63 M | CANN | 99 | CANN0 | pp128 | 134.69 +/- 0.00 |
| qwen3 0.6B F16 | 1.40 GiB | 751.63 M | CANN | 99 | CANN0 | pp512 | 78.60 +/- 0.00 |
| qwen3 0.6B F16 | 1.40 GiB | 751.63 M | CANN | 99 | CANN0 | tg64 | 9.97 +/- 0.00 |
| qwen3 0.6B F16 | 1.40 GiB | 751.63 M | AscendRC | 99 | — | pp128 | 1186.11 +/- 0.00 |
| qwen3 0.6B F16 | 1.40 GiB | 751.63 M | AscendRC | 99 | — | pp512 | 1400.34 +/- 0.00 |
| qwen3 0.6B F16 | 1.40 GiB | 751.63 M | AscendRC | 99 | — | tg64 | 20.46 +/- 0.00 |

</details>

## Directory Structure

| Layer | Directory | Description |
|---|---|---|
| Layer 0 (Runtime) | `src/runtime/` | Context management, memory, kernel registration and launch (`rtDevBinaryRegister` / `rtKernelLaunch`) |
| Layer 1 (Core ops) | `kernels/core/`, `src/core/` | GEMM/GEMV, cast/copy, elementwise, activation, norm, softmax, indexing |
| Layer 2 (Domain ops) | `kernels/quant/`, `kernels/llm/`, `src/quant/`, `src/llm/` | Quantized GEMV/GEMM (`Q4`/`Q8`/`IQ`, etc.), RoPE, Flash Attention, SSM conv, GDN, MoE helpers |
| Optional adapter | `kernels/adapters/ggml/`, `src/adapters/ggml/` | `ggml` block-format adapter (can be disabled with `ASCKIT_ENABLE_GGML_ADAPTER=OFF`) |
| Backend plugin | `backends/ggml-ascendrc/` | Out-of-tree `ggml-ascendrc` dynamic backend plugin for [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (enabled with `ASCKIT_BUILD_LLAMA_BACKEND=ON`) |

## Compatibility

- CANN Toolkit: 9.2.5
- Tested device: Orange Pi AI Pro 20T (Ascend 310B1)
- Operating system: Ubuntu 22.04 aarch64

## Prerequisites

Building requires the CANN Toolkit and Python 3 (used by `cmake/embed_binary.py` to generate embedded arrays and the kernel registry). Running the tests also requires [GoogleTest](https://github.com/google/googletest).

Source the CANN environment before configuring:

```bash
source /path/to/Ascend/cann/set_env.sh
```

Verify the environment with:

```bash
echo "$ASCEND_HOME_PATH"
command -v bisheng
```

## Build & Install

### 1. Clone the repository

```bash
git clone https://github.com/xvyv99/ascendrc-kit.git
cd ascendrc-kit
```

### 2. Build

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build -j"$(nproc)"
```

<details>
<summary>Common CMake options</summary>

| Option | Default | Description |
|---|---|---|
| `ASCKIT_BUILD_SHARED` | `ON` | Build shared library `libasckit.so` |
| `ASCKIT_BUILD_STATIC` | `ON` | Build static library `libasckit.a` |
| `ASCKIT_DEFAULT_SHARED` | `ON` | Alias `asckit::asckit` to the shared library |
| `ASCKIT_ENABLE_GGML_ADAPTER` | `ON` | Build the optional `ggml` adapter layer |
| `ASCKIT_BUILD_LLAMA_BACKEND` | `OFF` | Build the out-of-tree `llama.cpp` plugin `libggml-ascendrc.so` (requires `-DLLAMA_CPP_DIR`) |
| `ASCKIT_HOTLOAD_KERNELS` | `OFF` | Allow overriding `.o` kernels at runtime via `ASCKIT_KERNEL_DIR` |
| `ASCKIT_ENABLE_TESTS` | `OFF` | Build unit tests and shared-library smoke test (requires GTest) |
| `ASCKIT_ENABLE_BENCH` | `OFF` | Build micro-benchmarks |
| `ASCKIT_ENABLE_EXAMPLES` | `OFF` | Build examples |

</details>

### 3. Install

```bash
cmake --install build
```

Installing to the default `/usr/local` prefix requires appropriate permissions (`sudo`).

<details>
<summary>Installed artifacts</summary>

- `<prefix>/include/asckit/*`
- `<prefix>/lib/libasckit.so*`, `<prefix>/lib/libasckit.a`
- `<prefix>/lib/cmake/asckit/asckitConfig.cmake`
- `<prefix>/lib/cmake/asckit/asckitConfigVersion.cmake`
- `<prefix>/lib/cmake/asckit/asckitTargets*.cmake`

When `-DASCKIT_BUILD_LLAMA_BACKEND=ON` is set, `<prefix>/lib/libggml-ascendrc.so` is also installed.

</details>

## Using with Upstream `llama.cpp`

After building upstream `llama.cpp` (`-DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON`), enable `-DASCKIT_BUILD_LLAMA_BACKEND=ON -DLLAMA_CPP_DIR=/path/to/llama.cpp` to build `libggml-ascendrc.so`, then load it at runtime via `GGML_BACKEND_PATH`:

```bash
export GGML_BACKEND_PATH="$PWD/install/lib/libggml-ascendrc.so"
/path/to/llama.cpp/build/bin/llama-bench -m /path/to/model.gguf -ngl 99 -p 128,512 -n 64 -t 3
```

> [!WARNING]
> If upstream `llama.cpp` was built without `-DGGML_BACKEND_DL=ON` (default `OFF`), `llama-cli` silently skips `GGML_BACKEND_PATH` and falls back to CPU. Either build upstream with `-DGGML_BACKEND_DL=ON`, or pass `--device AscendRC0` **before** `-ngl 99`.

See [backends/ggml-ascendrc/README.md](backends/ggml-ascendrc/README.md) for full build options, tested upstream commit, and `GGML_ASCENDRC_*` environment variables.

## Tests

Running the test suite requires [GoogleTest](https://github.com/google/googletest):

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DASCKIT_ENABLE_TESTS=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

| Test target | Description |
|---|---|
| `asckit_tests` | GTest unit tests (runtime and operator accuracy) |
| `asckit_shared_smoke` | Shared library `libasckit.so` smoke test |
| `ggml_ascendrc_smoke` | `libggml-ascendrc.so` `dlopen` and symbol export check (requires `ASCKIT_BUILD_LLAMA_BACKEND=ON`) |

## Benchmark

Measured with `llama-bench` using the `ggml-ascendrc` backend (Orange Pi AI Pro 20T, Ascend 310B1, CANN 9.2.5, `-ngl 99`):

| Model | `pp128` | `pp512` | `tg` | Notes |
|---|---:|---:|---:|---|
| `Qwen3-0.6B Q4_0` (`403 MiB`) | `1193.45` | `1424.14` | `55.08` (`tg64`) | `-r 2` |
| `Qwen3.5-0.8B Q4_K_M` (`497 MiB`) | `225.87` | `259.15` | `11.33` (`tg64`) | `-r 2` |
| [`Qwen4-35B-A3B UD-Q2_K_XL`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q2_K_XL) (`25.77 GiB`) | `28.23` | — | `7.37` (`tg16`) | `GGML_ASCENDRC_DENSE_Q4=3 GGML_ASCENDRC_IQ3_COMPACT_MAX=0 -t 3` |

> [!NOTE]
> `Qwen4-35B-A3B UD-Q2_K_XL` is large and should be stored on an external SSD or eMMC; running directly from an SD card will be very slow.

## Runtime Environment Variables

| Variable | Description |
|---|---|
| `ASCKIT_DISABLE_HYBRID` | Disable the CPU NEON + NPU hybrid thread pool in `adapters/ggml` |
| `ASCKIT_KERNEL_DIR` | Only effective when `-DASCKIT_HOTLOAD_KERNELS=ON`; loads `.o` kernels from the given directory at runtime |

## License

This project is licensed under the Apache-2.0 License. See [LICENSE](LICENSE) for details.
