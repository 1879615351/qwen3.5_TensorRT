cmake_minimum_required(VERSION 3.18)
project(qwen_trt_runtime LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# TensorRT
set(TENSORRT_DIR "/usr")
find_library(NVINFER_LIB nvinfer PATHS ${TENSORRT_DIR}/lib ${TENSORRT_DIR}/lib/x86_64-linux-gnu /usr/local/tensorrt/lib)
find_path(NVINFER_INCLUDE NvInfer.h PATHS ${TENSORRT_DIR}/include ${TENSORRT_DIR}/include/x86_64-linux-gnu /usr/local/tensorrt/include)

if(NOT NVINFER_LIB)
    message(FATAL_ERROR "TensorRT nvinfer library not found")
endif()

include_directories(${NVINFER_INCLUDE} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# Simple runtime
add_executable(qwen_runtime src/main.cpp)
target_link_libraries(qwen_runtime PRIVATE ${NVINFER_LIB} cudart dl)
target_compile_options(qwen_runtime PRIVATE -O3)

install(TARGETS qwen_runtime DESTINATION bin)
