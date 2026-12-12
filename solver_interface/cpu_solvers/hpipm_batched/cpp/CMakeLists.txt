cmake_minimum_required(VERSION 3.16)
project(hpipm_batched LANGUAGES CXX)

# Batched HPIPM (optimal control QPs) with OpenMP, as a shared library with a C interface. Build:
#
#   cmake -S . -B build && cmake --build build
#
# HPIPM and BLASFEO are not built here: point HPIPM_DIR at an HPIPM build that contains libhpipm.so and include/ (the shared
# library already contains BLASFEO), and BLASFEO_INCLUDE_DIR at the BLASFEO headers that HPIPM was built with.

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(HPIPM_DIR "$ENV{HPIPM_LIB_DIR}" CACHE PATH "Directory with libhpipm.so and include/")
set(BLASFEO_INCLUDE_DIR "/opt/blasfeo/include" CACHE PATH "BLASFEO headers (as used to build HPIPM)")
if(NOT HPIPM_DIR)
  message(FATAL_ERROR "Set HPIPM_DIR (-DHPIPM_DIR=... or the HPIPM_LIB_DIR environment variable) to an HPIPM build")
endif()
if(NOT EXISTS ${HPIPM_DIR}/libhpipm.so OR NOT EXISTS ${HPIPM_DIR}/include/hpipm_d_ocp_qp.h)
  message(FATAL_ERROR "HPIPM_DIR=${HPIPM_DIR} must contain libhpipm.so and include/hpipm_d_ocp_qp.h")
endif()
find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(hpipm_batched SHARED src/hpipm_batched.cpp)
target_include_directories(hpipm_batched PRIVATE include ${HPIPM_DIR}/include ${BLASFEO_INCLUDE_DIR})
target_link_libraries(hpipm_batched PRIVATE ${HPIPM_DIR}/libhpipm.so OpenMP::OpenMP_CXX)
set_target_properties(hpipm_batched PROPERTIES BUILD_RPATH ${HPIPM_DIR} INSTALL_RPATH ${HPIPM_DIR})
target_compile_options(hpipm_batched PRIVATE -O3 -fvisibility=hidden -Wall -Wextra)
target_compile_definitions(hpipm_batched PRIVATE NDEBUG)
