cmake_minimum_required(VERSION 3.20)
project(slimserve_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(slimserve_core STATIC src/slimserve_core.cpp)
target_include_directories(slimserve_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(slimserve_core PRIVATE -O3 -Wall -Wextra -Wpedantic)

add_library(slimserve_bridge SHARED src/slimserve_c_api.cpp)
target_link_libraries(slimserve_bridge PRIVATE slimserve_core)
target_include_directories(slimserve_bridge PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(slimserve_bridge PRIVATE -O3 -Wall -Wextra -Wpedantic)

add_executable(slimserve_bridge_probe ../tests/bridge_probe.cpp)
target_link_libraries(slimserve_bridge_probe PRIVATE slimserve_bridge)
target_include_directories(slimserve_bridge_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(slimserve_bridge_probe PRIVATE -O3 -Wall -Wextra -Wpedantic)
