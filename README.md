# AscendRC Kit

[简体中文](README.zh-CN.md)

![GitHub License](https://img.shields.io/github/license/xvyv99/ascendrc-kit?style=flat-square)

**AscendRC Kit** is a lightweight collection of Ascend C operators for Ascend 310B devices in RC mode. It is primarily designed to provide basic matrix operations and type conversion capabilities for the `ggml-ascendrc` backend in the customized [`llama.cpp`](https://github.com/xvyv99/llama.cpp).

This project is intended for specific `llama.cpp` inference workloads.

> [!WARNING]
> AscendRC Kit is still experimental. Its API, operator behavior, and build process may change without backward compatibility.

## Background

[`llama.cpp`](https://github.com/ggml-org/llama.cpp) already provides a `ggml-cann` backend, but this backend mainly depends on CANN NN operators and fused operators. Support for these operators is limited on Ascend 310B devices in RC mode, so the existing backend cannot run directly on these devices.

AscendRC Kit provides some of the basic operations required by `llama.cpp` inference through custom Ascend C operators. These operators are invoked by a separate `ggml-ascendrc` backend.

The current implementation focuses on basic operators used in matrix multiplication and quantized inference paths. It is not intended to fully replace `ggml-cann` or provide a complete LLM NPU backend.

## Compatibility

- CANN Toolkit: Community Edition 8.5.0
- Tested device: Orange Pi AI Pro 20T (Ascend 310B1)
- Operating system: Ubuntu 22.04.5 LTS, AArch64

Other CANN versions and Ascend products have not been fully validated. Orange Pi AI Pro 8T and Atlas 200I DK A2 may work without modification, but this project does not guarantee compatibility.

## Prerequisites

Building the project requires [CANN Community Edition 8.5.0](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/850/index/index.html). To run the tests, install [GoogleTest](https://github.com/google/googletest) first.

Before configuring the project, source the CANN environment:

```bash
source /path/to/Ascend/cann/set_env.sh
````

Use the following commands to verify the environment:

```bash
echo "$ASCEND_HOME_PATH"
command -v asc_opc
```

> [!NOTE]
> If `asc_opc` cannot be found, add `/path/to/Ascend/cann/aarch64-linux/bin` to `PATH`:
>
> ```bash
> export PATH=/home/HwHiAiUser/Ascend/cann/aarch64-linux/bin:$PATH
> ```

## Build

### 1. Clone the repository

```bash
git clone https://github.com/xvyv99/ascendrc-kit.git
cd ascendrc-kit
```

### 2. Compile

Configure the project first:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release
```

The build process is divided into two steps. First, compile the operator Kernel-side binaries:

```bash
cmake --build build --target binary -j"$(nproc)"
```

Then compile the Host-side code and the `asckit` operator wrapper, and package the operators as a `.run` installer:

```bash
cmake --build build --target package asckit -j"$(nproc)"
```

After this step, an installer named in the form of `custom_opp_<target_os>_aarch64.run` will be generated in the `build` directory. The exact filename may vary depending on the Linux distribution used for compilation.

### 3. Install

AscendRC Kit consists of two parts:

1. The CANN custom operator package;
2. The public `libasckit.a` library, header file, and CMake package configuration.

Both parts must be installed correctly.

#### Install the custom operators

Run the generated installer:

```bash
bash build/custom_opp_<target_os>_aarch64.run
```

After installation, the custom operator headers and libraries are usually located under:

```text
${ASCEND_HOME_PATH}/opp/vendors/customize
```

The actual installation path depends on the CANN environment and the operator package configuration.

When CANN is installed under the current user's home directory, `sudo` is usually not required. A system-wide CANN installation may require additional write permissions.

For more information, refer to the Ascend documentation on [custom operator package deployment](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0069.html).

#### Install the AscendRC Kit C API

By default, the library is installed under `/usr/local/`:

```bash
sudo cmake --install build \
  --component asckit
```

The following files are installed:

* `/usr/local/include/asckit.h`
* `/usr/local/lib/libasckit.a`
* `/usr/local/lib/cmake/asckit/asckitConfig.cmake`
* `/usr/local/lib/cmake/asckit/asckitConfigVersion.cmake`

## Tests

### Configure the test environment

The tests depend on [GoogleTest](https://github.com/google/googletest):

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_TESTS=ON
```

The test executables are excluded from the default build and must be built explicitly:

```bash
cmake --build build \
  --target kernel_tests asckit_tests \
  -j"$(nproc)"
```

### Run the tests

Use `ctest` to run all tests:

```bash
ctest --test-dir build --output-on-failure
```

The test executables can also be run directly. Their exact paths may vary depending on the build directory layout.

The tests are divided into two categories:

| Test target    | Description                                       |
| -------------- | ------------------------------------------------- |
| `kernel_tests` | Directly tests the CANN custom operators          |
| `asckit_tests` | Tests the public C API and its runtime management |

## TODO

AscendRC Kit currently prioritizes the requirements of the `ggml-ascendrc` backend. Future work may include:

* A more stable INT8-to-FP32 output path;
* Quantization and dequantization operators required for W8A8 inference;
* Additional GGML operations commonly used by `llama.cpp`;

## License

This project is licensed under the Apache-2.0 License. See [LICENSE](LICENSE) for details.
