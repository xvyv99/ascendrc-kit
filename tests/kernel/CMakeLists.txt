file(GLOB test_srcs test_*.cpp)

add_executable(kernel_tests EXCLUDE_FROM_ALL ${test_srcs})
target_include_directories(kernel_tests
    PUBLIC
        $<BUILD_INTERFACE:${CANN_INC}>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_BINARY_DIR}/autogen
)

target_link_libraries(
    kernel_tests PRIVATE GTest::gtest GTest::gtest_main ${CANN_LIBS}
)
target_link_directories(kernel_tests
    PUBLIC
        ${CANN_LIB}
)

gtest_discover_tests(kernel_tests)
