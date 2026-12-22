cmake_minimum_required(VERSION 3.20)

find_package(GTest REQUIRED)

add_executable(asckit_tests
    test_runtime.cpp
    test_cast_copy.cpp
    test_gemm.cpp
    test_core_ops.cpp
    test_llm_ops.cpp
)

target_include_directories(asckit_tests
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/include
)

# Link against static by default when available to validate embedded symbols,
# while also keeping a separate smoke test linked against shared when both exist.
if(ASCKIT_BUILD_STATIC)
    target_link_libraries(asckit_tests PRIVATE asckit::static GTest::gtest_main)
else()
    target_link_libraries(asckit_tests PRIVATE asckit::shared GTest::gtest_main)
endif()

# Register as a single CTest entry so aclInit()/aclFinalize() runs once
# across all parameterized tests (~4s total instead of ~3.5s per test case).
# Use `./build/dev/tests/asckit_tests --gtest_filter=...` for targeted runs.
add_test(NAME asckit_tests COMMAND asckit_tests)
set_tests_properties(asckit_tests PROPERTIES LABELS "unit")

if(ASCKIT_BUILD_SHARED AND ASCKIT_BUILD_STATIC)
    add_executable(asckit_shared_smoke
        test_shared_smoke.cpp
    )
    target_include_directories(asckit_shared_smoke
        PRIVATE
            ${CMAKE_SOURCE_DIR}/include
    )
    target_link_libraries(asckit_shared_smoke PRIVATE asckit::shared)
    add_test(NAME asckit_shared_smoke COMMAND asckit_shared_smoke)
    set_tests_properties(asckit_shared_smoke PROPERTIES LABELS "smoke")
endif()
