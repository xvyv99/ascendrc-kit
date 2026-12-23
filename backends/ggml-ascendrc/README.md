# `ggml-ascendrc`

Out-of-tree `llama.cpp` backend plugin for **Ascend 310B RC** (`dav-m300`), built on top of `ascendrc-kit`.

> [!NOTE]
> Tested against upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp) commit `15dd768f9` (`GGML_BACKEND_API_VERSION = 3`). Because this plugin includes internal headers (`ggml-backend-impl.h`, `ggml-impl.h`, `ggml-quants.h`) and links `libggml-base.so`, major upstream updates may require rebuilding or adjustment.

## Build

### 1. Build upstream `llama.cpp`

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_BACKEND_DL=ON
cmake --build llama.cpp/build --target llama-bench llama-cli llama-server -j"$(nproc)"
```

### 2. Build `libggml-ascendrc.so`

Source the CANN environment, then configure `ascendrc-kit` with `ASCKIT_BUILD_LLAMA_BACKEND=ON`:

```bash
source /path/to/Ascend/cann/set_env.sh

cmake -S /path/to/ascendrc-kit -B /path/to/ascendrc-kit/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/path/to/ascendrc-kit/install \
  -DASCKIT_BUILD_LLAMA_BACKEND=ON \
  -DLLAMA_CPP_DIR=/path/to/llama.cpp
cmake --build /path/to/ascendrc-kit/build -j"$(nproc)"
cmake --install /path/to/ascendrc-kit/build
```

| CMake Option | Default | Description |
|---|---|---|
| `ASCKIT_BUILD_LLAMA_BACKEND` | `OFF` | Build `libggml-ascendrc.so` (requires `ASCKIT_ENABLE_GGML_ADAPTER=ON`) |
| `LLAMA_CPP_DIR` | `""` | Path to upstream `llama.cpp` source tree |
| `LLAMA_CPP_BUILD_DIR` | `<LLAMA_CPP_DIR>/build` | Path to `llama.cpp` build directory containing `libggml-base.so` |

## Run

Load the plugin via `GGML_BACKEND_PATH` without modifying upstream `llama.cpp`:

```bash
source /path/to/Ascend/cann/set_env.sh
export GGML_BACKEND_PATH=/path/to/ascendrc-kit/install/lib/libggml-ascendrc.so

# Benchmark
/path/to/llama.cpp/build/bin/llama-bench -m /path/to/model.gguf -ngl 99 -p 128,512 -n 64 -t 3

# Interactive CLI (put --device AscendRC0 before -ngl 99 if GGML_BACKEND_DL=OFF)
/path/to/llama.cpp/build/bin/llama-cli -m /path/to/model.gguf --device AscendRC0 -ngl 99 -t 3
```

You should see `load_backend: loaded AscendRC backend from ...` in stderr.

> [!WARNING]
> If upstream `llama.cpp` was built with the default `-DGGML_BACKEND_DL=OFF`, `cpu` is statically registered and `llama-cli` silently skips auto-loading `GGML_BACKEND_PATH` (falling back to CPU!). Either build upstream `llama.cpp` with `-DGGML_BACKEND_DL=ON` (recommended above) or pass `--device AscendRC0` **before** `-ngl 99`.

## Supported Weight Formats

| Format | Packing / Path | Notes |
|---|---|---|
| `F16`, `BF16` | `nz128` (when `ne[1] % 128 == 0`, `ne[0] % 1024 == 0`, `<= 8192`) | Direct FP16/BF16 GEMM/GEMV |
| `Q4_0` | `i4nz` (`nz128`) | Dense & MoE experts (`mul_mat_id`) |
| `Q8_0` | `i8nz` / `s256` / `k8192` / planar | Optional dense repack to `Q4_0` via `GGML_ASCENDRC_DENSE_Q4>=2` |
| `Q4_K` | planar | K-quant GEMV / `mul_mat_id` / dequant |
| `Q5_K` | compact (default) / `i8nz` / planar | Optional dense repack to `Q4_0` via `GGML_ASCENDRC_DENSE_Q4>=3` |
| `Q6_K` | `i8nz` / planar | Optional `output.weight` repack to `Q4_0` via `GGML_ASCENDRC_DENSE_Q4>=1` |
| `IQ3_XXS` | compact / `i4nz` (`q4_odd`) | MoE experts; `GGML_ASCENDRC_IQ3_I4NZ=0` forces lossless compact unpack |
| `IQ3_S` | `i4nz` (`q4_odd`) | MoE experts (lossless) |
| `IQ4_XS` | compact | MoE experts; disable via `GGML_ASCENDRC_IQ4_XS=0` |

Other quantization formats (e.g. `Q2_K`, `Q3_K`, `IQ2_*`) fall back to CPU.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GGML_ASCENDRC_PROFILE` | unset | Set to print per-op graph timing breakdown |
| `GGML_ASCENDRC_DISABLE_FUSION` | unset | Set to `1` to disable `graph_opt` fusions |
| `GGML_ASCENDRC_MAX_BUF_MB` | `1024` | Per-allocation buffer cap in MiB (avoids >=16 GiB SMMU BW cliff) |
| `GGML_ASCENDRC_DENSE_FIRST` | `1` | Set to `0` to disable prioritizing dense weights during allocation |
| `GGML_ASCENDRC_DENSE_Q4` | `0` | Opt-in dense repack to `Q4_0 i4nz` (`1`=`output.weight` Q6_K, `2`=+Q8_0, `3`=+Q5_K) |
| `GGML_ASCENDRC_Q5K_COMPACT` | `1` | Set to `0` to disable compact `Q5_K` packing |
| `GGML_ASCENDRC_IQ3_COMPACT` | `1` | Set to `0` to disable compact `IQ3` packing |
| `GGML_ASCENDRC_IQ3_COMPACT_MAX` | `-1` | Exclusive upper bound on `blk.<il>` index for compact `IQ3` (`-1` = no cap, `0` disables `blk.*`) |
| `GGML_ASCENDRC_IQ4_XS` | `1` | Set to `0` to disable `IQ4_XS` compact packing |
| `GGML_ASCENDRC_IQ3_I4NZ` | `1` | Set to `0` for lossless compact unpack (`IQ3_XXS` default maps max magnitude `62 -> 60`, `99.89%` exact, for ~2.6x streaming BW) |
| `GGML_ASCENDRC_MMAP_BUFT` | `0` | Set to `1` to expose `buffer_from_host_ptr` device capability |
