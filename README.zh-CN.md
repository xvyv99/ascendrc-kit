# AscendRC Kit

[![License](https://img.shields.io/github/license/xvyv99/ascendrc-kit?style=flat-square)](LICENSE)

**AscendRC Kit** 是一个面向 Ascend 310B RC 形态设备的轻量级 AscendC 算子集合, 主要用于为定制版 [`llama.cpp`](https://github.com/xvyv99/llama.cpp) 中的 `ggml-ascendrc` 后端提供基础矩阵运算和类型转换能力.

且本项目面向特定的 `llama.cpp` 推理负载.

> [!WARNING]
> AscendRC Kit 目前仍处于实验阶段. API, 算子行为和构建方式可能发生不兼容变更.

## 项目背景

[`llama.cpp`](https://github.com/ggml-org/llama.cpp) 已提供 `ggml-cann` 后端, 但该后端主要依赖 CANN NN 算子和融合算子. 在 Ascend 310B RC 形态设备上, 这些算子的支持范围较为有限, 因此现有后端无法直接运行.

AscendRC Kit 通过自定义 Ascend C 算子补充 `llama.cpp` 推理过程中需要的部分基础操作, 并由单独的 `ggml-ascendrc` 后端负责调用.

当前实现重点解决矩阵乘法和量化路径中的基础算子问题, 而不是完整替代 `ggml-cann`, 也不是提供一个完整的 LLM NPU 后端.

## 兼容性
- CANN Toolkit: Community Edition 8.5.0
- 测试设备: Orange Pi AI Pro 20T (Ascend 310B1)
- 系统: Ubuntu 22.04.5 LTS aarch64

目前没有对其他 CANN 版本或其他 Ascend 产品进行完整验证. Orange Pi AI Pro 8T 和 Atlas 200I DK A2 或许可以在不做更改的情形下运行, 但本项目不做保证. 

## 前置依赖

构建项目需要 [CANN 社区版 8.5.0](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/index/index.html). 如需运行测试, 则请先安装 [GoogleTest](https://github.com/google/googletest)

配置项目前, 先加载 CANN 环境:

```bash
source /path/to/Ascend/cann/set_env.sh
```

可以使用以下命令确认环境是否正确:

```bash
echo "$ASCEND_HOME_PATH"
command -v asc_opc
```

> [!NOTE]
> 如果发现 `asc_opc` 并没有找到, 那么请在 `PATH` 路径中加上 `/path/to/Ascend/cann/aarch64-linux/bin` 这个路径:
> ```bash
> export PATH=/home/HwHiAiUser/Ascend/cann/aarch64-linux/bin:$PATH
> ```

## 构建

### 1. 获取源码

```bash
git clone https://github.com/xvyv99/ascendrc-kit.git
cd ascendrc-kit
```

### 2. 编译

开始需要对项目进行配置:
```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release
```

编译分为两步进行. 先编译算子的 kernel 侧二进制:
```bash
cmake --build build --target binary -j"$(nproc)"
```

然后, 编译 host 侧代码和相关的算子封装层 `asckit`, 并将算子打包成 `.run` 格式的安装包:
```bash
cmake --build build --target package asckit -j"$(nproc)" 
```
这步完成后, 会在 `build` 文件夹下生成名为 `custom_opp_<target_os>_aarch64.run` 格式的安装包, 具体名称可能会因为编译的 linux 发行版而有所变动.

### 3. 安装

AscendRC Kit 包含两部分:

1. CANN 自定义算子包;
2. 对外提供的 `libasckit.a`, 头文件和 CMake Package 配置.

两部分都需要正确安装.

#### 安装自定义算子

执行对应的安装包:
```bash
bash build/custom_opp_<target_os>_aarch64.run
```

安装完成后, 自定义算子的头文件和库通常会位于:

```text
${ASCEND_HOME_PATH}/opp/vendors/customize
```

具体安装位置取决于 CANN 环境和算子安装包配置. 

当 CANN 安装在当前用户目录时, 通常不需要使用 `sudo`. 如果使用系统级 CANN 安装, 则可能需要相应的写入权限. 

更多细节可以参考 Ascend 官方文档 [算子包部署](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0069.html)

#### 安装 AscendRC Kit C API

默认安装到 `/usr/local/` 下
```bash
sudo cmake --install build \
  --component asckit 
```

安装后主要包含:
- `/usr/local/include/asckit.h`
- `/usr/local/lib/libasckit.a`
- `/usr/local/lib/cmake/asckit/asckitConfig.cmake`
- `/usr/local/lib/cmake/asckit/asckitConfigVersion.cmake`

## 测试

### 配置测试环境

测试依赖 [GoogleTest](https://github.com/google/googletest):

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_TESTS=ON
```

测试可执行文件默认不包含在常规构建目标中, 需要显式构建:

```bash
cmake --build build \
  --target kernel_tests asckit_tests \
  -j"$(nproc)"
```

### 执行测试

可以利用 `ctest` 一键执行所有测试:
```bash
ctest --test-dir build --output-on-failure
```
也可以直接运行测试程序. 具体路径可能随构建目录结构发生变化.

测试分为两类:

| 测试目标 | 说明 |
|---|---|
| `kernel_tests` | 直接测试 CANN 自定义算子 |
| `asckit_tests` | 测试对外 C API 及其运行时管理 |

## TODO

AscendRC Kit 当前优先服务于 `ggml-ascendrc` 后端, 后续可能继续补充:
- 更稳定的 INT8 到 FP32 输出路径;
- W8A8 推理所需的量化和反量化算子;
- 更多 `llama.cpp` 常用 GGML 操作;

## License

本项目采用 Apache-2.0 License, 详见 [LICENSE](LICENSE).
