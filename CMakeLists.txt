cmake_minimum_required(VERSION 3.20)
project(ascendrc-kit VERSION 0.3.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Keep exported symbol tables minimal (public C API marked with ASCKIT_API).
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ASCKIT_BUILD_STATIC         "Build static library libasckit.a"               ON)
option(ASCKIT_BUILD_SHARED         "Build shared library libasckit.so"              ON)
option(ASCKIT_DEFAULT_SHARED       "Alias asckit::asckit to shared library"         ON)
option(ASCKIT_ENABLE_GGML_ADAPTER  "Build optional ggml block adapter layer"        ON)
option(ASCKIT_BUILD_LLAMA_BACKEND  "Build out-of-tree llama.cpp ggml-ascendrc plugin" OFF)
option(ASCKIT_HOTLOAD_KERNELS      "Allow ASCKIT_KERNEL_DIR .o override at runtime" OFF)
option(ASCKIT_ENABLE_TESTS         "Build GTest unit tests"                         OFF)
option(ASCKIT_ENABLE_BENCH         "Build micro-benchmarks"                         OFF)
option(ASCKIT_ENABLE_EXAMPLES      "Build examples"                                 OFF)

if(NOT ASCKIT_BUILD_STATIC AND NOT ASCKIT_BUILD_SHARED)
    message(FATAL_ERROR "At least one of ASCKIT_BUILD_STATIC or ASCKIT_BUILD_SHARED must be ON.")
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(Ascend310B)
include(AscendKernel)

# ---------------------------------------------------------------------------
# Device kernels (dav-m300, compiled directly via bisheng -x cce)
#   Layer 1: kernels/core/*
#   Layer 2: kernels/quant/*, kernels/llm/*
# ---------------------------------------------------------------------------
asckit_add_kernel(
    NAME cast_copy
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/core/cast_copy.cpp"
    ENTRIES
        asckit_k_cast_f32_to_f16
        asckit_k_cast_f16_to_f32
        asckit_k_cast_f32_to_bf16
        asckit_k_cast_bf16_to_f32
        asckit_k_cast_i32_to_f32
        asckit_k_cast_f32_to_i32
        asckit_k_cast_f16_to_i8
        asckit_k_cast_i8_to_f16
        asckit_k_copy_bytes
)

asckit_add_kernel(
    NAME gemm_f16
    NO_AUTO_SYNC
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/core/gemm_f16.cpp"
    ENTRIES
        asckit_k_gemm_f16_f32
        asckit_k_gemm_f16_f16
        asckit_k_gemm_f16_f32_fast128
        asckit_k_gemm_f16_f16_fast128
        asckit_k_gemm_bf16_f32
        asckit_k_gemm_bf16_bf16
)

asckit_add_kernel(
    NAME gemm_f16_f32_mixed
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/core/gemm_f16_f32_mixed.cpp"
    ENTRIES
        asckit_k_gemm_f16_f32_mixed
)

asckit_add_kernel(
    NAME gemv_f16
    NO_AUTO_SYNC
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/core/gemv_f16.cpp"
    ENTRIES
        asckit_k_gemv_f16_f32
        asckit_k_gemv_f16_f32_bhead
        asckit_k_gemv_f32_f32
)

asckit_add_kernel(
    NAME gemm_i8
    NO_AUTO_SYNC
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/core/gemm_i8.cpp"
    ENTRIES
        asckit_k_gemm_i8_i32
        asckit_k_gemm_i8_i32_fast128
        asckit_k_gemm_i8_f32
        asckit_k_gemm_i8_f16_deq
)

asckit_add_kernel(
    NAME elementwise
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/core/elementwise.cpp"
    ENTRIES
        asckit_k_ewise_f32
        asckit_k_ewise_f16
        asckit_k_scale_f32
        asckit_k_clamp_f32
        asckit_k_fill_f32
        asckit_k_fill_f16
)

asckit_add_kernel(
    NAME activation
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/core/activation.cpp"
    ENTRIES
        asckit_k_unary_f32
        asckit_k_unary_f16
        asckit_k_glu_f32
        asckit_k_glu_f16
        asckit_k_unary_mul_add_f32
)

asckit_add_kernel(
    NAME norm
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/core/norm.cpp"
    ENTRIES
        asckit_k_rms_norm_f32
        asckit_k_l2_norm_f32
        asckit_k_add_rms_norm_f32
        asckit_k_sum_rows_f32
        asckit_k_layer_norm_f32
)

asckit_add_kernel(
    NAME softmax
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/core/softmax.cpp"
    ENTRIES
        asckit_k_softmax_f32
)

asckit_add_kernel(
    NAME indexing
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/core/indexing.cpp"
    ENTRIES
        asckit_k_get_rows_f32
        asckit_k_get_rows_f16
        asckit_k_get_rows_f16_nz128
        asckit_k_get_rows_q8_0_planar
        asckit_k_set_rows_f32
        asckit_k_set_rows_f16
        asckit_k_set_rows_f16_transpose_2d
        asckit_k_cont_4d_f32
        asckit_k_cont_4d_f16
        asckit_k_concat_4d_u16
        asckit_k_concat_4d_u32
        asckit_k_repeat_4d_u16
        asckit_k_repeat_4d_u32
        asckit_k_pad_4d_u16
        asckit_k_pad_4d_u32
)

asckit_add_kernel(
    NAME gemv_q8
    NO_AUTO_SYNC
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/quant/gemv_q8.cpp"
    ENTRIES
        asckit_k_gemv_q8_0_planar
        asckit_k_gemv_q8_0_i8nz
)

asckit_add_kernel(
    NAME gemv_i8nz_ext
    NO_AUTO_SYNC
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/quant/gemv_i8nz_ext.cpp"
    ENTRIES
        asckit_k_gemv_q8_0_i8nz_s256
        asckit_k_gemv_q8_0_i8nz_k8192
        asckit_k_gemv_q5k_i8nz_affine
        asckit_k_gemv_q6k_i8nz_s16
        asckit_k_dequant_q5k_i8nz_to_f16
        asckit_k_dequant_q6k_i8nz_to_f16
)

asckit_add_kernel(
    NAME gemv_q4
    NO_AUTO_SYNC
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/quant/gemv_q4.cpp"
    ENTRIES
        asckit_k_gemv_q4_0_i4nz
        asckit_k_gemv_q4_0_i4nz_multi
        asckit_k_gemv_q4_0_i4nz_id
        asckit_k_gemv_q4_odd_i4nz_id
        asckit_k_dequant_q4_0_i4nz_to_f16
)

asckit_add_kernel(
    NAME gemv_iq
    NO_AUTO_SYNC
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/quant/gemv_iq.cpp"
    ENTRIES
        asckit_k_gemv_iq3_xxs_id
        asckit_k_gemv_iq4_xs_id
        asckit_k_quant_a_i8_eo_f32
)

asckit_add_kernel(
    NAME gemv_kq_compact
    NO_AUTO_SYNC
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/quant/gemv_kq_compact.cpp"
    ENTRIES
        asckit_k_gemv_q5k_compact
        asckit_k_gemv_q6k_compact
)

asckit_add_kernel(
    NAME gemm_mtp_m16
    NO_AUTO_SYNC
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/quant/gemm_mtp_m16.cpp"
    ENTRIES
        asckit_k_gemm_q8_0_i8nz_s256_m16
        asckit_k_gemm_q8_0_i8nz_k8192_m16
        asckit_k_gemm_q6k_i8nz_s16_m16
        asckit_k_gemm_q5k_compact_m16
)

asckit_add_kernel(
    NAME gemm_quant_f16
    NO_AUTO_SYNC
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/quant/gemm_quant_f16.cpp"
    ENTRIES
        asckit_k_gemm_q4_0_i4nz_f16
        asckit_k_gemm_q8_0_i8nz_f16
)

asckit_add_kernel(
    NAME dequant_q8
    NO_AUTO_SYNC
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/quant/dequant_q8.cpp"
    ENTRIES
        asckit_k_dequant_q8_0_planar_to_f16
        asckit_k_dequant_q8_0_i8nz_to_f16
        asckit_k_dequant_q8_0_i8nz_s256_to_f16
)

asckit_add_kernel(
    NAME gemm_q8_planar
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/quant/gemm_q8_planar.cpp"
    ENTRIES
        asckit_k_gemm_q8_0_planar
)

asckit_add_kernel(
    NAME rope
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/llm/rope.cpp"
    ENTRIES
        asckit_k_rope_f32
        asckit_k_rms_norm_rope_f32
)

asckit_add_kernel(
    NAME flash_attn
    NO_AUTO_SYNC
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/llm/flash_attn.cpp"
    ENTRIES
        asckit_k_flash_attn_f16kv
)

asckit_add_kernel(
    NAME ssm_conv
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/llm/ssm_conv.cpp"
    ENTRIES
        asckit_k_ssm_conv_f32
)

asckit_add_kernel(
    NAME gated_delta_net
    NO_AUTO_SYNC
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/llm/gated_delta_net.cpp"
    ENTRIES
        asckit_k_gated_delta_net_f32
        asckit_k_gated_delta_net_replay_f32
)

asckit_add_kernel(
    NAME qwen4_ops
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/llm/qwen4_ops.cpp"
    ENTRIES
        asckit_k_dsv4_hc_pre_f32
        asckit_k_dsv4_hc_post_f32
        asckit_k_moe_weighted_sum_f32
        asckit_k_batched_dot_m_f32
        asckit_k_top_k_mask_f16
        asckit_k_top_k_mask_f32
        asckit_k_lightning_indexer_f32
        asckit_k_argsort_f32
)

if(ASCKIT_ENABLE_GGML_ADAPTER)
    asckit_add_kernel(
        NAME kquant_ggml
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/adapters/ggml/kquant_ggml.cpp"
        ENTRIES
            asckit_k_dequant_kquant_f16
            asckit_k_gemv_kquant_f32
            asckit_k_mul_mat_id_kquant_f32
            asckit_k_get_rows_kquant_f32
    )
    asckit_add_kernel(
        NAME kquant_planar
        NO_AUTO_SYNC
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/adapters/ggml/kquant_planar.cpp"
        ENTRIES
            asckit_k_dequant_kquant_planar_f16
            asckit_k_gemv_kquant_planar_f32
            asckit_k_mul_mat_id_kquant_planar_f32
            asckit_k_get_rows_kquant_planar_f32
    )
endif()

asckit_finalize_kernels(
    OUT_SOURCES ASCKIT_KERNEL_EMBED_SOURCES
    TARGET_NAME asckit_kernels
)

# ---------------------------------------------------------------------------
# Host library (shared OBJECT target -> static and/or shared outputs)
# ---------------------------------------------------------------------------
set(ASCKIT_HOST_SOURCES
    src/runtime/context.cpp
    src/runtime/kernel_loader.cpp
    src/runtime/memory.cpp
    src/runtime/workspace.cpp
    src/core/cast_copy.cpp
    src/core/layout.cpp
    src/core/gemm.cpp
    src/core/elementwise.cpp
    src/core/norm_softmax.cpp
    src/core/indexing.cpp
    src/quant/quant_ops.cpp
    src/llm/llm_ops.cpp
    ${ASCKIT_KERNEL_EMBED_SOURCES}
)

if(ASCKIT_ENABLE_GGML_ADAPTER)
    list(APPEND ASCKIT_HOST_SOURCES
        src/adapters/ggml/pack_ggml.cpp
        src/adapters/ggml/ggml_ops.cpp
        src/adapters/ggml/kquant_ops.cpp
        src/adapters/ggml/iq_ops.cpp
    )
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
        set_source_files_properties(src/adapters/ggml/kquant_ops.cpp
            PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod+fp16"
        )
    endif()
endif()

add_library(asckit_objects OBJECT ${ASCKIT_HOST_SOURCES})
add_dependencies(asckit_objects asckit_kernels)

target_compile_definitions(asckit_objects
    PUBLIC
        $<$<BOOL:${ASCKIT_ENABLE_GGML_ADAPTER}>:ASCKIT_WITH_GGML_ADAPTER=1>
    PRIVATE
        $<$<BOOL:${ASCKIT_HOTLOAD_KERNELS}>:ASCKIT_HOTLOAD_KERNELS=1>
)

target_compile_options(asckit_objects
    PRIVATE
        -Wall -Wextra -Wpedantic
        -Wno-unused-parameter
)

target_include_directories(asckit_objects
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    SYSTEM PUBLIC
        $<BUILD_INTERFACE:${ASCKIT_CANN_INCLUDE_DIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/include
    SYSTEM PRIVATE
        ${ASCKIT_CANN_RUNTIME_INCLUDE_DIRS}
)

set(ASCKIT_EXPORT_TARGETS "")

if(ASCKIT_BUILD_STATIC)
    add_library(asckit_static STATIC $<TARGET_OBJECTS:asckit_objects>)
    add_library(asckit::static ALIAS asckit_static)
    set_target_properties(asckit_static PROPERTIES
        OUTPUT_NAME asckit
        EXPORT_NAME static
    )
    target_include_directories(asckit_static
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
            ${ASCKIT_CANN_INCLUDE_DIR}
    )
    target_link_directories(asckit_static PUBLIC ${ASCKIT_CANN_LIB_DIR})
    target_compile_definitions(asckit_static PUBLIC $<$<BOOL:${ASCKIT_ENABLE_GGML_ADAPTER}>:ASCKIT_WITH_GGML_ADAPTER=1>)
    target_link_libraries(asckit_static PUBLIC ascendcl runtime)
    list(APPEND ASCKIT_EXPORT_TARGETS asckit_static)
endif()

if(ASCKIT_BUILD_SHARED)
    add_library(asckit_shared SHARED $<TARGET_OBJECTS:asckit_objects>)
    add_library(asckit::shared ALIAS asckit_shared)
    set_target_properties(asckit_shared PROPERTIES
        OUTPUT_NAME asckit
        EXPORT_NAME shared
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
        BUILD_RPATH "${ASCKIT_CANN_LIB_DIR}"
        INSTALL_RPATH "${ASCKIT_CANN_LIB_DIR}"
    )
    target_include_directories(asckit_shared
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
            ${ASCKIT_CANN_INCLUDE_DIR}
    )
    target_link_directories(asckit_shared
        PUBLIC  ${ASCKIT_CANN_LIB_DIR}
        PRIVATE ${ASCKIT_CANN_LIB_DIR}
    )
    target_link_libraries(asckit_shared
        PUBLIC  ascendcl
        PRIVATE runtime
    )
    target_compile_definitions(asckit_shared PUBLIC $<$<BOOL:${ASCKIT_ENABLE_GGML_ADAPTER}>:ASCKIT_WITH_GGML_ADAPTER=1>)
    list(APPEND ASCKIT_EXPORT_TARGETS asckit_shared)
endif()

if(ASCKIT_BUILD_SHARED AND ASCKIT_DEFAULT_SHARED)
    add_library(asckit::asckit ALIAS asckit_shared)
elseif(ASCKIT_BUILD_STATIC)
    add_library(asckit::asckit ALIAS asckit_static)
else()
    add_library(asckit::asckit ALIAS asckit_shared)
endif()

# ---------------------------------------------------------------------------
# Install & CMake package export
# ---------------------------------------------------------------------------
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS ${ASCKIT_EXPORT_TARGETS}
    EXPORT asckitTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY include/asckit
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(EXPORT asckitTargets
    NAMESPACE asckit::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/asckit
)

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/asckitConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/asckitConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/asckit
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/asckitConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/asckitConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/asckitConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/asckit
)

# ---------------------------------------------------------------------------
# Tests / Benchmarks / Examples
# ---------------------------------------------------------------------------
if(ASCKIT_ENABLE_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(ASCKIT_ENABLE_BENCH)
    add_subdirectory(bench)
endif()

if(ASCKIT_ENABLE_EXAMPLES)
    add_subdirectory(examples)
endif()

if(ASCKIT_BUILD_LLAMA_BACKEND)
    add_subdirectory(backends/ggml-ascendrc)
endif()
