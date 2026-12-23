# Locate CANN toolkit and configure direct bisheng compilation for Ascend 310B (dav-m300).

if(NOT DEFINED ASCKIT_CANN_ROOT)
    if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
        set(ASCKIT_CANN_ROOT "$ENV{ASCEND_HOME_PATH}"
            CACHE PATH "Path to CANN installation (default: $ASCEND_HOME_PATH)")
    else()
        message(FATAL_ERROR
            "ASCEND_HOME_PATH is not set. Source your CANN set_env.sh or pass -DASCKIT_CANN_ROOT=...")
    endif()
endif()

set(ASCKIT_CANN_INCLUDE_DIR "${ASCKIT_CANN_ROOT}/include")
set(ASCKIT_CANN_LIB_DIR     "${ASCKIT_CANN_ROOT}/lib64")

if(NOT EXISTS "${ASCKIT_CANN_INCLUDE_DIR}/acl/acl.h")
    message(FATAL_ERROR "Cannot find acl/acl.h under ${ASCKIT_CANN_INCLUDE_DIR}")
endif()

# Private runtime headers required by rtDevBinaryRegister / rtKernelLaunch.
set(ASCKIT_CANN_RUNTIME_INCLUDE_DIRS
    "${ASCKIT_CANN_ROOT}/aarch64-linux/pkg_inc/runtime"
    "${ASCKIT_CANN_ROOT}/aarch64-linux/pkg_inc"
    "${ASCKIT_CANN_ROOT}/aarch64-linux/include/experiment/msprof"
)

foreach(_req_dir
    "${ASCKIT_CANN_ROOT}/aarch64-linux/pkg_inc/runtime"
    "${ASCKIT_CANN_ROOT}/aarch64-linux/ascendc/include/basic_api"
    "${ASCKIT_CANN_ROOT}/aarch64-linux/asc/include/adv_api"
)
    if(NOT EXISTS "${_req_dir}")
        message(FATAL_ERROR
            "Missing required CANN directory: ${_req_dir}. "
            "AscendRC Kit is only tested with CANN 9.2.5 on Ascend 310B1.")
    endif()
endforeach()

find_program(ASCKIT_BISHENG_EXECUTABLE
    NAMES bisheng ccec
    HINTS "${ASCKIT_CANN_ROOT}/bin" "${ASCKIT_CANN_ROOT}/compiler/bin"
    REQUIRED
)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Verified include paths for Ascend C basic API on CANN 9.2.5 / dav-m300.
set(ASCKIT_KERNEL_INCLUDE_DIRS
    "${ASCKIT_CANN_ROOT}/include"
    "${ASCKIT_CANN_ROOT}/include/ascendc"
    "${ASCKIT_CANN_ROOT}/aarch64-linux/ascendc/include/basic_api"
    "${ASCKIT_CANN_ROOT}/aarch64-linux/ascendc/include/basic_api/impl"
    "${ASCKIT_CANN_ROOT}/aarch64-linux/ascendc/include/basic_api/interface"
    "${ASCKIT_CANN_ROOT}/aarch64-linux/asc/include"
    "${ASCKIT_CANN_ROOT}/aarch64-linux/asc/include/adv_api"
    "${CMAKE_SOURCE_DIR}/kernels/include"
)

set(ASCKIT_BISHENG_INCLUDE_FLAGS "")
foreach(_inc IN LISTS ASCKIT_KERNEL_INCLUDE_DIRS)
    if(EXISTS "${_inc}")
        list(APPEND ASCKIT_BISHENG_INCLUDE_FLAGS "-I${_inc}")
    endif()
endforeach()

# Flags mirror CANN's m300_intf_pub while bypassing legacy_modules' hardcoded m200 bug.
# Note: -x cce MUST precede the source file and -std=c++17 is required by CANN 9.2.5 headers.
set(ASCKIT_BISHENG_FLAGS
    -c -x cce -std=c++17
    --cce-aicore-arch=dav-m300
    --cce-aicore-only
    --cce-auto-sync
    --cce-mask-opt
    -mllvm -cce-aicore-function-stack-size=16000
    -mllvm -cce-aicore-addr-transform
    -mllvm -cce-aicore-or-combine=false
    -mllvm -instcombine-code-sinking=false
    -mllvm -cce-aicore-jump-expand=false
    -mllvm -cce-aicore-mask-opt=false
    -O2
)

message(STATUS "asckit: CANN root = ${ASCKIT_CANN_ROOT}")
message(STATUS "asckit: bisheng   = ${ASCKIT_BISHENG_EXECUTABLE}")
