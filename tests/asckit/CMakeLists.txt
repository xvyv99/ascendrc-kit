file(GLOB test_srcs test_*.cpp)

add_executable(asckit_tests EXCLUDE_FROM_ALL ${test_srcs})
target_include_directories(asckit_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/tests
)

target_link_libraries(asckit_tests PRIVATE
    GTest::gtest GTest::gtest_main
    asckit
)
gtest_discover_tests(asckit_tests)
