cmake_minimum_required(VERSION 3.20)

add_executable(asckit_bench_vector bench_vector.cpp)
target_include_directories(asckit_bench_vector PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(asckit_bench_vector PRIVATE asckit::asckit)

add_executable(asckit_bench_gemm bench_gemm.cpp)
target_include_directories(asckit_bench_gemm PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(asckit_bench_gemm PRIVATE asckit::asckit)

add_executable(asckit_bench_phase3 bench_phase3.cpp)
target_include_directories(asckit_bench_phase3 PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(asckit_bench_phase3 PRIVATE asckit::asckit)
