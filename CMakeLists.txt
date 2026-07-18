cmake_minimum_required(VERSION 3.16.0)
project(ascendrc-kit LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(NOT DEFINED ENV{ASCEND_HOME_PATH})
        message(FATAL_ERROR "ASCEND_HOME_PATH is not set. "
                            "Source your CANN set_env.sh before configuring.")
    endif()
    set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}"
        CACHE PATH "Path to CANN installation (default: $ASCEND_HOME_PATH)")
endif()

if(NOT DEFINED ASCEND_PYTHON_EXECUTABLE)
    set(ASCEND_PYTHON_EXECUTABLE python3
        CACHE STRING "Python 3 executable for CANN code generation")
endif()

find_program(ASC_OPC_EXECUTABLE NAMES asc_opc)
if(NOT ASC_OPC_EXECUTABLE)
    message(WARNING "asc_opc not found in PATH, kernel compilation may fail")
endif()

find_package(ASC REQUIRED
    HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake
)

set(vendor_name "customize")
set(ASCEND_COMPUTE_UNIT "ascend310b")

set(CANN_INC ${ASCEND_CANN_PACKAGE_PATH}/include)
set(CANN_LIB ${ASCEND_CANN_PACKAGE_PATH}/lib64)

set(CANN_LIBS
    ascendcl
    cust_opapi
    nnopbase
)

add_subdirectory(kernels)
add_subdirectory(asckit)

set(ENABLE_TESTS OFF CACHE BOOL "Build test suite (requires GTest and asckit)")
if(ENABLE_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
