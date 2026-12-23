if(NOT ASCKIT_ENABLE_GGML_ADAPTER)
    message(FATAL_ERROR "ASCKIT_BUILD_LLAMA_BACKEND requires ASCKIT_ENABLE_GGML_ADAPTER=ON.")
endif()

set(LLAMA_CPP_DIR "" CACHE PATH "Path to upstream llama.cpp source tree")
set(LLAMA_CPP_BUILD_DIR "" CACHE PATH "Path to llama.cpp build directory (defaults to <LLAMA_CPP_DIR>/build)")

if(NOT LLAMA_CPP_DIR)
    message(FATAL_ERROR "ASCKIT_BUILD_LLAMA_BACKEND=ON requires -DLLAMA_CPP_DIR=/path/to/llama.cpp")
endif()

set(_ASCKIT_GGML_INC "${LLAMA_CPP_DIR}/ggml/include")
set(_ASCKIT_GGML_SRC "${LLAMA_CPP_DIR}/ggml/src")

foreach(_hdr
    "${_ASCKIT_GGML_INC}/ggml.h"
    "${_ASCKIT_GGML_INC}/ggml-backend.h"
    "${_ASCKIT_GGML_SRC}/ggml-backend-impl.h"
    "${_ASCKIT_GGML_SRC}/ggml-impl.h"
    "${_ASCKIT_GGML_SRC}/ggml-quants.h"
)
    if(NOT EXISTS "${_hdr}")
        message(FATAL_ERROR "Missing required llama.cpp header: ${_hdr}")
    endif()
endforeach()

file(STRINGS "${_ASCKIT_GGML_SRC}/ggml-backend-impl.h" _api_ver_line
    REGEX "#define GGML_BACKEND_API_VERSION[ \t]+[0-9]+"
)
if(_api_ver_line MATCHES "GGML_BACKEND_API_VERSION[ \t]+([0-9]+)")
    set(_ggml_api_ver "${CMAKE_MATCH_1}")
    if(NOT _ggml_api_ver EQUAL 3)
        message(WARNING "Tested with GGML_BACKEND_API_VERSION=3, found ${_ggml_api_ver} in ${LLAMA_CPP_DIR}")
    endif()
endif()

if(NOT LLAMA_CPP_BUILD_DIR)
    set(_ASCKIT_LLAMA_BUILD "${LLAMA_CPP_DIR}/build")
else()
    set(_ASCKIT_LLAMA_BUILD "${LLAMA_CPP_BUILD_DIR}")
endif()

find_library(ASCKIT_GGML_BASE_LIB
    NAMES ggml-base
    HINTS
        "${_ASCKIT_LLAMA_BUILD}/bin"
        "${_ASCKIT_LLAMA_BUILD}/ggml/src"
        "${_ASCKIT_LLAMA_BUILD}/lib"
        "${_ASCKIT_LLAMA_BUILD}/lib64"
    NO_DEFAULT_PATH
)

if(NOT ASCKIT_GGML_BASE_LIB)
    message(FATAL_ERROR
        "Could not find libggml-base in ${_ASCKIT_LLAMA_BUILD}. "
        "Build upstream llama.cpp (with BUILD_SHARED_LIBS=ON) first, or pass -DLLAMA_CPP_BUILD_DIR=..."
    )
endif()

message(STATUS "ggml-ascendrc: llama.cpp=${LLAMA_CPP_DIR}, ggml-base=${ASCKIT_GGML_BASE_LIB}")

add_library(ggml-ascendrc MODULE
    ggml-ascendrc.cpp
    context.cpp
    buffer.cpp
    ops.cpp
    graph_opt.cpp
)

set_target_properties(ggml-ascendrc PROPERTIES
    PREFIX "lib"
    OUTPUT_NAME "ggml-ascendrc"
    INSTALL_RPATH "$ORIGIN;${ASCKIT_CANN_LIB_DIR}"
)

target_include_directories(ggml-ascendrc
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${_ASCKIT_GGML_INC}
        ${_ASCKIT_GGML_SRC}
)

target_compile_definitions(ggml-ascendrc
    PRIVATE
        GGML_USE_ASCENDRC
        GGML_BACKEND_DL
        GGML_BACKEND_BUILD
        GGML_BACKEND_SHARED
        GGML_SHARED
)

target_link_libraries(ggml-ascendrc
    PRIVATE
        asckit::asckit
        "${ASCKIT_GGML_BASE_LIB}"
)

install(TARGETS ggml-ascendrc
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(ASCKIT_ENABLE_TESTS)
    add_executable(ggml_ascendrc_smoke test_plugin_load.cpp)
    target_link_libraries(ggml_ascendrc_smoke PRIVATE ${CMAKE_DL_LIBS})
    add_dependencies(ggml_ascendrc_smoke ggml-ascendrc)
    add_test(
        NAME ggml_ascendrc_smoke
        COMMAND ggml_ascendrc_smoke "$<TARGET_FILE:ggml-ascendrc>"
    )
endif()
