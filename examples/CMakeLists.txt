cmake_minimum_required(VERSION 3.20)
project(asckit_example LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT TARGET asckit::asckit)
    find_package(asckit REQUIRED)
endif()

add_executable(asckit_minimal_example minimal_example.cpp)
target_link_libraries(asckit_minimal_example PRIVATE asckit::asckit)
