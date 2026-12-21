# Helper macros to compile standalone dav-m300 .o kernels and embed them as
# aligned C++ byte arrays (PIC-safe for both libasckit.a and libasckit.so).

set(ASCKIT_KERNEL_OUT_DIR "${CMAKE_BINARY_DIR}/kernels")
set(ASCKIT_EMBED_OUT_DIR  "${CMAKE_BINARY_DIR}/generated")
set(ASCKIT_EMBED_SCRIPT   "${CMAKE_SOURCE_DIR}/cmake/embed_binary.py")

file(MAKE_DIRECTORY "${ASCKIT_KERNEL_OUT_DIR}")
file(MAKE_DIRECTORY "${ASCKIT_EMBED_OUT_DIR}")

set_property(GLOBAL PROPERTY ASCKIT_KERNEL_NAMES "")
set_property(GLOBAL PROPERTY ASCKIT_KERNEL_OBJS "")
set_property(GLOBAL PROPERTY ASCKIT_KERNEL_EMBED_SRCS "")
set_property(GLOBAL PROPERTY ASCKIT_KERNEL_MANIFEST "")

function(asckit_add_kernel)
    cmake_parse_arguments(ARG "NO_AUTO_SYNC" "NAME;SOURCE" "ENTRIES;DEPENDS" ${ARGN})
    if(NOT ARG_NAME OR NOT ARG_SOURCE OR NOT ARG_ENTRIES)
        message(FATAL_ERROR "asckit_add_kernel requires NAME, SOURCE, and ENTRIES.")
    endif()

    set(_obj "${ASCKIT_KERNEL_OUT_DIR}/${ARG_NAME}.o")
    set(_embed_cpp "${ASCKIT_EMBED_OUT_DIR}/${ARG_NAME}.embed.cpp")

    set(_flags ${ASCKIT_BISHENG_FLAGS})
    if(ARG_NO_AUTO_SYNC)
        list(REMOVE_ITEM _flags "--cce-auto-sync")
    endif()

    file(GLOB _common_headers CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/kernels/include/*.h"
        "${CMAKE_SOURCE_DIR}/kernels/include/*.hpp"
    )

    add_custom_command(
        OUTPUT "${_obj}"
        COMMAND "${ASCKIT_BISHENG_EXECUTABLE}"
                ${_flags}
                "${ARG_SOURCE}"
                ${ASCKIT_BISHENG_INCLUDE_FLAGS}
                -o "${_obj}"
        DEPENDS "${ARG_SOURCE}" ${_common_headers} ${ARG_DEPENDS}
        COMMENT "Compiling dav-m300 kernel ${ARG_NAME}.o"
        VERBATIM
    )

    # Convenience target so developers can rebuild a single kernel in ~2s
    # when running with ASCKIT_KERNEL_DIR hot-loading enabled.
    add_custom_target("kernel_${ARG_NAME}" DEPENDS "${_obj}")

    add_custom_command(
        OUTPUT "${_embed_cpp}"
        COMMAND "${Python3_EXECUTABLE}" "${ASCKIT_EMBED_SCRIPT}"
                embed
                --name "${ARG_NAME}"
                --input "${_obj}"
                --output "${_embed_cpp}"
        DEPENDS "${_obj}" "${ASCKIT_EMBED_SCRIPT}"
        COMMENT "Embedding kernel binary ${ARG_NAME}"
        VERBATIM
    )

    string(JOIN "," _entries_csv ${ARG_ENTRIES})
    set_property(GLOBAL APPEND PROPERTY ASCKIT_KERNEL_NAMES "${ARG_NAME}")
    set_property(GLOBAL APPEND PROPERTY ASCKIT_KERNEL_OBJS "${_obj}")
    set_property(GLOBAL APPEND PROPERTY ASCKIT_KERNEL_EMBED_SRCS "${_embed_cpp}")
    set_property(GLOBAL APPEND PROPERTY ASCKIT_KERNEL_MANIFEST "${ARG_NAME}=${_entries_csv}")
endfunction()

function(asckit_finalize_kernels)
    cmake_parse_arguments(ARG "" "OUT_SOURCES;TARGET_NAME" "" ${ARGN})
    get_property(_objs GLOBAL PROPERTY ASCKIT_KERNEL_OBJS)
    get_property(_embed_srcs GLOBAL PROPERTY ASCKIT_KERNEL_EMBED_SRCS)
    get_property(_manifest GLOBAL PROPERTY ASCKIT_KERNEL_MANIFEST)

    set(_registry_cpp "${ASCKIT_EMBED_OUT_DIR}/kernel_registry.cpp")
    set(_manifest_file "${ASCKIT_EMBED_OUT_DIR}/kernel_manifest.txt")
    string(JOIN "\n" _manifest_text ${_manifest})
    file(WRITE "${_manifest_file}" "${_manifest_text}\n")

    add_custom_command(
        OUTPUT "${_registry_cpp}"
        COMMAND "${Python3_EXECUTABLE}" "${ASCKIT_EMBED_SCRIPT}"
                registry
                --manifest "${_manifest_file}"
                --output "${_registry_cpp}"
        DEPENDS "${_manifest_file}" "${ASCKIT_EMBED_SCRIPT}"
        COMMENT "Generating kernel registry"
        VERBATIM
    )

    add_custom_target("${ARG_TARGET_NAME}" DEPENDS ${_objs} ${_embed_srcs} "${_registry_cpp}")
    set(${ARG_OUT_SOURCES} ${_embed_srcs} "${_registry_cpp}" PARENT_SCOPE)
endfunction()
