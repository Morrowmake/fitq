# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)
project(fitq2_core LANGUAGES CXX)

include(CheckLanguage)
include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(FITQ2_CORE_ENABLE_CUDA "Enable CUDA kernel test targets if nvcc is available" ON)
option(FITQ2_CORE_ENABLE_AVX512 "Build AVX-512 VNNI CPU backend (x86_64 Cascade Lake+)" ON)
option(FITQ2_CORE_BUILD_TESTS "Build fitq2_core unit and planted-fault tests" ON)

add_library(fitq2_core_headers INTERFACE)
target_include_directories(fitq2_core_headers INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
)

add_library(fitq2_core INTERFACE)
target_link_libraries(fitq2_core INTERFACE fitq2_core_headers)

if(FITQ2_CORE_ENABLE_AVX512 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  add_library(fitq2_core_cpu STATIC src/cpu_avx512vnni.cpp)
  target_link_libraries(fitq2_core_cpu PUBLIC fitq2_core_headers)
  target_compile_options(fitq2_core_cpu PRIVATE -O3 -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vnni -mf16c -mfma)
  target_link_libraries(fitq2_core INTERFACE fitq2_core_cpu)
endif()

if(FITQ2_CORE_BUILD_TESTS)
  foreach(host_test test_general_fallback_host test_planted_fault_host test_phase1_host test_phase2_host)
    add_executable(${host_test} tests/${host_test}.cpp)
    target_link_libraries(${host_test} PRIVATE fitq2_core_headers)
    target_compile_options(${host_test} PRIVATE -O3)
    add_test(NAME fitq2_${host_test} COMMAND ${host_test})
  endforeach()

  if(TARGET fitq2_core_cpu)
    add_executable(test_cpu_avx512vnni_host tests/test_cpu_avx512vnni_host.cpp)
    target_link_libraries(test_cpu_avx512vnni_host PRIVATE fitq2_core_cpu)
    target_compile_options(test_cpu_avx512vnni_host PRIVATE -O3)
    add_test(NAME fitq2_test_cpu_avx512vnni_host COMMAND test_cpu_avx512vnni_host)
  endif()

  if(FITQ2_CORE_ENABLE_CUDA)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
      enable_language(CUDA)
      set(CMAKE_CUDA_STANDARD 17)
      set(CMAKE_CUDA_STANDARD_REQUIRED ON)
      if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 80 86)
      endif()
      foreach(cu_test test_headers_compile_cuda test_phase1_codec_cuda test_phase2_cuda)
        add_executable(${cu_test} tests/${cu_test}.cu)
        target_link_libraries(${cu_test} PRIVATE fitq2_core_headers)
        target_compile_options(${cu_test} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
        add_test(NAME fitq2_${cu_test} COMMAND ${cu_test})
      endforeach()
    endif()
  endif()
endif()
