set(ops_srcs
    ${CMAKE_CURRENT_SOURCE_DIR}/mm_custom.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mm_custom_quant.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/matmul_custom.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/batch_matmul_custom.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cast_custom.cpp
)

npu_op_code_gen(
    SRC ${ops_srcs}
    PACKAGE ${package_name}
    COMPILE_OPTIONS -g
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_opapi ACLNN ${autogen_aclnn_src})

file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH ${ops_srcs} ${proto_src})

file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_optiling TILING ${ops_srcs} ${fallback_src})
