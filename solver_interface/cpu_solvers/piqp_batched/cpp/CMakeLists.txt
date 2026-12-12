cmake_minimum_required(VERSION 3.21)
project(piqp_batched LANGUAGES CXX)

# Batched PIQP (dense and sparse backends) with OpenMP, as a shared library with
# a C interface. Build:
#
#   cmake -S . -B build -G Ninja && cmake --build build
#
# PIQP is header only. By default the v0.6.2 release (the version of the
# `piqp` Python wheel) is fetched from GitHub; point PIQP_INCLUDE_DIR at a
# directory that contains piqp/piqp.hpp to use a local copy instead.

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(PIQP_BATCHED_NATIVE "Compile with -march=native" ON)
set(PIQP_INCLUDE_DIR "" CACHE PATH "Directory containing piqp/piqp.hpp (fetched when empty)")

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(OpenMP REQUIRED COMPONENTS CXX)

if(NOT PIQP_INCLUDE_DIR)
  include(FetchContent)
  # SOURCE_SUBDIR points at a directory that does not exist, so that only the
  # sources are downloaded and PIQP's own CMake project is not configured.
  FetchContent_Declare(piqp
    GIT_REPOSITORY https://github.com/PREDICT-EPFL/piqp.git
    GIT_TAG v0.6.2
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR do_not_configure)
  FetchContent_MakeAvailable(piqp)
  set(PIQP_INCLUDE_DIR ${piqp_SOURCE_DIR}/include)
endif()
message(STATUS "PIQP headers: ${PIQP_INCLUDE_DIR}")

add_library(piqp_batched SHARED src/piqp_batched.cpp)
target_include_directories(piqp_batched PRIVATE include ${PIQP_INCLUDE_DIR})
target_link_libraries(piqp_batched PRIVATE Eigen3::Eigen OpenMP::OpenMP_CXX)
target_compile_options(piqp_batched PRIVATE -O3 -fvisibility=hidden -Wall -Wextra)
target_compile_definitions(piqp_batched PRIVATE NDEBUG)
if(PIQP_BATCHED_NATIVE)
  target_compile_options(piqp_batched PRIVATE -march=native)
endif()
