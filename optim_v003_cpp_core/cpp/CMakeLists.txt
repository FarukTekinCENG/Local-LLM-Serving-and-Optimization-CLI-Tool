cmake_minimum_required(VERSION 3.20)
project(slimserve_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(slimserve_core STATIC src/slimserve_core.cpp)
target_include_directories(slimserve_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(slimserve_core PRIVATE -O3 -Wall -Wextra -Wpedantic)

add_executable(slimserve_core_cli src/slimserve_core_cli.cpp)
target_link_libraries(slimserve_core_cli PRIVATE slimserve_core)
target_compile_options(slimserve_core_cli PRIVATE -O3 -Wall -Wextra -Wpedantic)

add_executable(slimserve_core_tests src/slimserve_core_tests.cpp)
target_link_libraries(slimserve_core_tests PRIVATE slimserve_core)
target_compile_options(slimserve_core_tests PRIVATE -O3 -Wall -Wextra -Wpedantic)
