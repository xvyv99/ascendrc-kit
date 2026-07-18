cmake_minimum_required(VERSION 3.16)
project(asckit-matmul-example LANGUAGES CXX)

find_package(asckit REQUIRED)

add_executable(matmul_example matmul_example.cpp)
target_link_libraries(matmul_example PRIVATE asckit::asckit)
