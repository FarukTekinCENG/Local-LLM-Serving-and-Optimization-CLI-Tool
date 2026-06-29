cmake_minimum_required(VERSION 3.20)
project(slimserve_kv_policy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(slimserve_kv_policy src/kv_policy.cpp)
target_include_directories(slimserve_kv_policy PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(slimserve_kv_policy PRIVATE -O3 -Wall -Wextra -Wpedantic)

add_executable(kv_policy_sim src/kv_policy_cli.cpp)
target_link_libraries(kv_policy_sim PRIVATE slimserve_kv_policy)
target_compile_options(kv_policy_sim PRIVATE -O3 -Wall -Wextra -Wpedantic)
