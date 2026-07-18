npu_op_kernel_options(ascendc_kernels ALL OPTIONS -g)

npu_op_kernel_sources(ascendc_kernels OP_TYPE MmCustom           KERNEL_FILE mm_custom.cpp)
npu_op_kernel_sources(ascendc_kernels OP_TYPE MmCustomInt8       KERNEL_FILE mm_custom.cpp)
npu_op_kernel_sources(ascendc_kernels OP_TYPE MatmulCustom       KERNEL_FILE matmul_custom.cpp)
npu_op_kernel_sources(ascendc_kernels OP_TYPE BatchMatmulCustom  KERNEL_FILE batch_matmul_custom.cpp)
npu_op_kernel_sources(ascendc_kernels OP_TYPE CastCustom         KERNEL_FILE cast_custom.cpp)
npu_op_kernel_sources(ascendc_kernels OP_TYPE CastI32ToF32Custom KERNEL_FILE cast_custom.cpp)
npu_op_kernel_sources(ascendc_kernels OP_TYPE CastF16ToI8Custom  KERNEL_FILE cast_custom.cpp)
npu_op_kernel_sources(ascendc_kernels OP_TYPE MmCustomQuant      KERNEL_FILE mm_custom_quant.cpp)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}/
    TILING_LIBRARY cust_optiling
)
