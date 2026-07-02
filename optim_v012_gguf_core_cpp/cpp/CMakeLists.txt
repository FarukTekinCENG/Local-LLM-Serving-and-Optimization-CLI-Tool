cmake_minimum_required(VERSION 3.20)
project(gguf_core_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(DEFAULT_LLAMA_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../venv/lib/python3.14/site-packages/include")
set(DEFAULT_LLAMA_LIBRARY_DIR "${CMAKE_CURRENT_LIST_DIR}/../../venv/lib/python3.14/site-packages/lib")
set(DEFAULT_LLAMA_CUDA_VENDOR_DIR "$ENV{HOME}/.lmstudio/extensions/backends/vendor/linux-llama-cuda12-vendor-v1")

if(DEFINED ENV{LLAMA_CPP_INCLUDE_DIR})
  set(DEFAULT_LLAMA_INCLUDE_DIR "$ENV{LLAMA_CPP_INCLUDE_DIR}")
endif()

if(DEFINED ENV{LLAMA_CPP_LIBRARY_DIR})
  set(DEFAULT_LLAMA_LIBRARY_DIR "$ENV{LLAMA_CPP_LIBRARY_DIR}")
endif()

set(LLAMA_CPP_INCLUDE_DIR "${DEFAULT_LLAMA_INCLUDE_DIR}" CACHE PATH "Directory containing llama.h")
set(LLAMA_CPP_LIBRARY_DIR "${DEFAULT_LLAMA_LIBRARY_DIR}" CACHE PATH "Directory containing libllama")
set(LLAMA_CPP_CUDA_VENDOR_DIR "${DEFAULT_LLAMA_CUDA_VENDOR_DIR}" CACHE PATH "Directory containing CUDA runtime libraries for CUDA libllama builds")

find_path(LLAMA_INCLUDE_DIR llama.h PATHS "${LLAMA_CPP_INCLUDE_DIR}" REQUIRED NO_DEFAULT_PATH)
set(LLAMA_LIBRARY "${LLAMA_CPP_LIBRARY_DIR}/libllama.so")
if(NOT EXISTS "${LLAMA_LIBRARY}")
  message(FATAL_ERROR "libllama.so not found at ${LLAMA_LIBRARY}")
endif()

add_executable(gguf_core_cpp_probe src/gguf_core_cpp_probe.cpp)
target_compile_options(gguf_core_cpp_probe PRIVATE -O3 -DNDEBUG -Wall -Wextra -Wpedantic)

add_executable(gguf_core_cpp_worker src/gguf_core_cpp_worker.cpp)
target_include_directories(gguf_core_cpp_worker PRIVATE "${LLAMA_INCLUDE_DIR}")
target_link_libraries(gguf_core_cpp_worker PRIVATE "${LLAMA_LIBRARY}" dl)
if(EXISTS "${LLAMA_CPP_CUDA_VENDOR_DIR}/libcudart.so.12")
  target_link_libraries(
    gguf_core_cpp_worker
    PRIVATE
      "${LLAMA_CPP_CUDA_VENDOR_DIR}/libcudart.so.12"
      "${LLAMA_CPP_CUDA_VENDOR_DIR}/libcublas.so.12"
      "${LLAMA_CPP_CUDA_VENDOR_DIR}/libcublasLt.so.12"
  )
  target_link_options(gguf_core_cpp_worker PRIVATE "-Wl,-rpath-link,${LLAMA_CPP_CUDA_VENDOR_DIR}")
endif()
target_compile_options(gguf_core_cpp_worker PRIVATE -O3 -DNDEBUG -Wall -Wextra -Wpedantic)
set_target_properties(
  gguf_core_cpp_worker
  PROPERTIES
    BUILD_RPATH "${LLAMA_CPP_LIBRARY_DIR};${LLAMA_CPP_CUDA_VENDOR_DIR}"
)
