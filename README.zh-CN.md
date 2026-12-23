# AscendRC Kit

[![License](https://img.shields.io/github/license/xvyv99/ascendrc-kit?style=flat-square)](LICENSE)

**AscendRC Kit** 是一个面向 Ascend 310B RC 形态设备的轻量级 Ascend C 算子库, 并附带面向 [`llama.cpp`](https://github.com/ggml-org/llama.cpp) 的树外 `ggml-ascendrc` 后端插件.

> [!WARNING]
> AscendRC Kit 目前仍处于实验阶段, API, 算子行为和构建方式可能发生不兼容变更.
> 且目前仅在 **CANN 9.2.5** 与 **Orange Pi AI Pro 20T (Ascend 310B1)** 上测试通过, 未对其他 CANN 版本或其他 Ascend 产品 (如 AI Pro 8T / 310B4) 进行验证, 不做兼容保证.

> [!NOTE]
> 当前版本直接通过 `bisheng -x cce` 编译 `dav-m300` kernel `.o` 并内嵌到库中, 运行时通过 `rtDevBinaryRegister` / `rtKernelLaunch` 加载执行, 不再需要 `asc_opc` 或 `.run` 自定义算子包.

## 项目背景

[`llama.cpp`](https://github.com/ggml-org/llama.cpp) 已提供 `ggml-cann` 后端, 但并未直接支持 Ascend 310B. 早期 CANN 版本 (如 8.5.0) 在 310B 上支持的算子寥寥无几; 到 9.2.5 之后新增了一些 `aclnn` 算子, 在 `ggml-cann` 上适配 310B 已经可行 (见 [llama.cpp#35426](https://github.com/ggml-org/llama.cpp/pull/35426)), 但基本只能跑通, 实际性能并不理想.

所以这也是为什么我们推出 AscendRC Kit , 其通过直接手写 Ascend C kernel, 在 Ascend 310B1 上尽可能压榨硬件性能, 并直接以插件形式接入上游 [`llama.cpp`](https://github.com/ggml-org/llama.cpp).

<details>
<summary><code>ggml-cann</code> vs <code>AscendRC</code> 同精度参考 (<code>llama-bench</code>, <code>-r 1</code>, <code>qwen3-0.6b-fp16.gguf</code>)</summary>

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

## 目录结构

| 层级 | 目录 | 说明 |
|---|---|---|
| Layer 0 (运行时) | `src/runtime/` | Context 管理, 内存, 内核注册与加载 (`rtDevBinaryRegister` / `rtKernelLaunch`) |
| Layer 1 (通用算子) | `kernels/core/`, `src/core/` | GEMM/GEMV, cast/copy, elementwise, activation, norm, softmax, indexing |
| Layer 2 (领域算子) | `kernels/quant/`, `kernels/llm/`, `src/quant/`, `src/llm/` | 量化 GEMV/GEMM (`Q4`/`Q8`/`IQ` 等), RoPE, Flash Attention, SSM conv, GDN, MoE 辅助算子 |
| 可选适配层 | `kernels/adapters/ggml/`, `src/adapters/ggml/` | `ggml` 块格式适配 (可通过 `ASCKIT_ENABLE_GGML_ADAPTER=OFF` 关闭) |
| 后端插件 | `backends/ggml-ascendrc/` | 面向 [`llama.cpp`](https://github.com/ggml-org/llama.cpp) 的树外 `ggml-ascendrc` 动态后端插件 (可通过 `ASCKIT_BUILD_LLAMA_BACKEND=ON` 开启) |

## 兼容性

- CANN Toolkit: 9.2.5
- 测试设备: Orange Pi AI Pro 20T (Ascend 310B1)
- 系统: Ubuntu 22.04 aarch64

## 前置依赖

构建项目需要 CANN Toolkit 与 Python 3 (用于 `cmake/embed_binary.py` 生成内嵌数组和注册表). 如需运行测试, 则请先安装 [GoogleTest](https://github.com/google/googletest).

配置项目前, 先加载 CANN 环境:

```bash
source /path/to/Ascend/cann/set_env.sh
```

可以使用以下命令确认环境是否正确:

```bash
echo "$ASCEND_HOME_PATH"
command -v bisheng
```

## 构建与安装

### 1. 获取源码

```bash
git clone https://github.com/xvyv99/ascendrc-kit.git
cd ascendrc-kit
```

### 2. 编译

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build -j"$(nproc)"
```

<details>
<summary>常用 CMake 选项</summary>

| 选项 | 默认值 | 说明 |
|---|---|---|
| `ASCKIT_BUILD_SHARED` | `ON` | 构建动态库 `libasckit.so` |
| `ASCKIT_BUILD_STATIC` | `ON` | 构建静态库 `libasckit.a` |
| `ASCKIT_DEFAULT_SHARED` | `ON` | 将 `asckit::asckit` 别名指向动态库 |
| `ASCKIT_ENABLE_GGML_ADAPTER` | `ON` | 编译可选的 `ggml` 适配层 |
| `ASCKIT_BUILD_LLAMA_BACKEND` | `OFF` | 编译树外 `llama.cpp` 插件 `libggml-ascendrc.so` (需配合 `-DLLAMA_CPP_DIR`) |
| `ASCKIT_HOTLOAD_KERNELS` | `OFF` | 允许运行时通过 `ASCKIT_KERNEL_DIR` 覆盖 `.o` |
| `ASCKIT_ENABLE_TESTS` | `OFF` | 构建单元测试与动态库冒烟测试 (依赖 GTest) |
| `ASCKIT_ENABLE_BENCH` | `OFF` | 构建微基准测试 |
| `ASCKIT_ENABLE_EXAMPLES` | `OFF` | 构建示例程序 |

</details>

### 3. 安装

```bash
cmake --install build
```

若使用默认的 `/usr/local` 前缀, 则需要相应写入权限 (`sudo`).

<details>
<summary>安装产物</summary>

- `<prefix>/include/asckit/*`
- `<prefix>/lib/libasckit.so*`, `<prefix>/lib/libasckit.a`
- `<prefix>/lib/cmake/asckit/asckitConfig.cmake`
- `<prefix>/lib/cmake/asckit/asckitConfigVersion.cmake`
- `<prefix>/lib/cmake/asckit/asckitTargets*.cmake`

若开启 `-DASCKIT_BUILD_LLAMA_BACKEND=ON`, 还会安装 `<prefix>/lib/libggml-ascendrc.so`.

</details>

## 接入上游 `llama.cpp`

构建好上游 `llama.cpp` (`-DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON`) 后, 在编译本仓库时打开 `-DASCKIT_BUILD_LLAMA_BACKEND=ON -DLLAMA_CPP_DIR=/path/to/llama.cpp` 即可产出 `libggml-ascendrc.so`. 运行时通过环境变量加载:

```bash
export GGML_BACKEND_PATH="$PWD/install/lib/libggml-ascendrc.so"
/path/to/llama.cpp/build/bin/llama-bench -m /path/to/model.gguf -ngl 99 -p 128,512 -n 64 -t 3
```

> [!WARNING]
> 若上游 `llama.cpp` 构建时未开启 `-DGGML_BACKEND_DL=ON` (默认 `OFF`), `llama-cli` 会静默跳过 `GGML_BACKEND_PATH` 并回退到 CPU. 请在构建上游时加上 `-DGGML_BACKEND_DL=ON`, 或在 `llama-cli` 的 `-ngl 99` **之前**显式传入 `--device AscendRC0`.

完整的构建参数, 已验证 commit 与 `GGML_ASCENDRC_*` 环境变量见 [backends/ggml-ascendrc/README.md](backends/ggml-ascendrc/README.md).

## 测试

配置测试需要 [GoogleTest](https://github.com/google/googletest):

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DASCKIT_ENABLE_TESTS=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

| 测试目标 | 说明 |
|---|---|
| `asckit_tests` | GTest 单元测试 (运行时与算子精度) |
| `asckit_shared_smoke` | 动态库 `libasckit.so` 冒烟测试 |
| `ggml_ascendrc_smoke` | `libggml-ascendrc.so` `dlopen` 与导出符号检查 (需开启 `ASCKIT_BUILD_LLAMA_BACKEND=ON`) |

## Benchmark

通过 `llama-bench` 加载 `ggml-ascendrc` 实测 (Orange Pi AI Pro 20T, Ascend 310B1, CANN 9.2.5, `-ngl 99`):

| 模型 | `pp128` | `pp512` | `tg` | 备注 |
|---|---:|---:|---:|---|
| `Qwen3-0.6B Q4_0` (`403 MiB`) | `1193.45` | `1424.14` | `55.08` (`tg64`) | `-r 2` |
| `Qwen3.5-0.8B Q4_K_M` (`497 MiB`) | `225.87` | `259.15` | `11.33` (`tg64`) | `-r 2` |
| [`Qwen4-35B-A3B UD-Q2_K_XL`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q2_K_XL) (`25.77 GiB`) | `28.23` | — | `7.37` (`tg16`) | `GGML_ASCENDRC_DENSE_Q4=3 GGML_ASCENDRC_IQ3_COMPACT_MAX=0 -t 3` |

> [!NOTE]
> `Qwen4-35B-A3B UD-Q2_K_XL` 体积较大, 建议存放在外置固态硬盘或 eMMC 上运行; 直接放在 SD 卡上速度会非常慢.

## 运行时环境变量

| 变量 | 说明 |
|---|---|
| `ASCKIT_DISABLE_HYBRID` | 设置后禁用 `adapters/ggml` 中的 CPU NEON + NPU 混合线程池 |
| `ASCKIT_KERNEL_DIR` | 仅在 `-DASCKIT_HOTLOAD_KERNELS=ON` 时生效, 用于运行时加载指定目录下的 `.o` |

## License

本项目采用 Apache-2.0 License, 详见 [LICENSE](LICENSE).
