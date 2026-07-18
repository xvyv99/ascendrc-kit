add_library(asckit STATIC
    src/lifecycle.cpp
    src/matmul.cpp
    src/matmul_i8.cpp
    src/cast.cpp
)
add_library(asckit::asckit ALIAS asckit)
set_target_properties(asckit PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(asckit
    PUBLIC
        $<BUILD_INTERFACE:${CANN_INC}>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_BINARY_DIR}/autogen
)
target_link_libraries(asckit PRIVATE ${CANN_LIBS})
target_link_directories(asckit PUBLIC ${CANN_LIB})

include(GNUInstallDirs)

install(TARGETS asckit ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT asckit)
install(FILES include/asckit.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT asckit)

include(CMakePackageConfigHelpers)

configure_package_config_file(
    cmake/asckitConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/asckitConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/asckit
    PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/asckitConfigVersion.cmake
    VERSION 0.1.0
    COMPATIBILITY SameMajorVersion
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/asckitConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/asckitConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/asckit
    COMPONENT asckit
)
