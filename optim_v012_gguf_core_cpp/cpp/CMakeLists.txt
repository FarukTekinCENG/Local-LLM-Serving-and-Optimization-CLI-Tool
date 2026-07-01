cmake_minimum_required(VERSION 3.20)
project(gguf_core_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(gguf_core_cpp_probe src/gguf_core_cpp_probe.cpp)
target_compile_options(gguf_core_cpp_probe PRIVATE -O2 -Wall -Wextra -Wpedantic)
