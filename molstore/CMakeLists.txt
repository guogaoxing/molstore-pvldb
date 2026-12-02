cmake_minimum_required(VERSION 3.18)
project(molstore VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(MOLSTORE_NATIVE_ARCH "Enable -march=native (AVX-512 / BMI2 on Zen 5)" ON)
option(MOLSTORE_BUILD_PYTHON "Build pybind11 Python extension _molstore_cpp" ON)
option(MOLSTORE_BUILD_TESTS "Build C++20 unit tests" ON)

set(GEMMI_INCLUDE_DIR "" CACHE PATH "Path to header-only gemmi include/ directory")
set(ZSTD_INCLUDE_DIR "" CACHE PATH "Path to zstd.h directory")
set(ZSTD_LIBRARY "" CACHE FILEPATH "Path to libzstd library")

# Find libzstd
if(NOT ZSTD_INCLUDE_DIR)
    find_path(ZSTD_INCLUDE_DIR NAMES zstd.h PATHS $ENV{MOLSTORE_ZSTD_PREFIX}/include /usr/include /usr/local/include $ENV{CONDA_PREFIX}/include)
endif()
if(NOT ZSTD_LIBRARY)
    find_library(ZSTD_LIBRARY NAMES zstd libzstd.so.1 libzstd.a PATHS $ENV{MOLSTORE_ZSTD_PREFIX}/lib /usr/lib /usr/lib/x86_64-linux-gnu /usr/local/lib $ENV{CONDA_PREFIX}/lib)
endif()
if(NOT ZSTD_INCLUDE_DIR OR NOT ZSTD_LIBRARY)
    message(FATAL_ERROR "libzstd not found! Pass -DZSTD_INCLUDE_DIR=... -DZSTD_LIBRARY=...")
endif()

# Find gemmi header-only include dir
if(NOT GEMMI_INCLUDE_DIR)
    find_path(GEMMI_INCLUDE_DIR NAMES gemmi/cif.hpp PATHS $ENV{MOLSTORE_GEMMI_INCLUDE} /usr/include /usr/local/include $ENV{CONDA_PREFIX}/include)
endif()
if(NOT GEMMI_INCLUDE_DIR)
    message(FATAL_ERROR "gemmi/cif.hpp not found! Pass -DGEMMI_INCLUDE_DIR=...")
endif()

find_package(Threads REQUIRED)

get_filename_component(ZSTD_LIB_DIR "${ZSTD_LIBRARY}" DIRECTORY)
set(CMAKE_BUILD_RPATH "${ZSTD_LIB_DIR}")
set(CMAKE_INSTALL_RPATH "${ZSTD_LIB_DIR}")
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)

set(MOLSTORE_CXX_FLAGS -O3 -Wall -Wextra -Wno-unused-parameter)
if(MOLSTORE_NATIVE_ARCH)
    list(APPEND MOLSTORE_CXX_FLAGS -march=native)
endif()

# Core static library
add_library(molstore_core STATIC
    src/codec_stardelta.cpp
    src/symmetry_engine.cpp
    src/spatial_index.cpp
    src/engine.cpp
    src/ingest_gemmi.cpp
    src/arrow_bridge.cpp
)
target_include_directories(molstore_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${GEMMI_INCLUDE_DIR}
    ${ZSTD_INCLUDE_DIR}
)
target_compile_options(molstore_core PRIVATE ${MOLSTORE_CXX_FLAGS})
target_link_libraries(molstore_core PUBLIC ${ZSTD_LIBRARY} Threads::Threads)

# CLI tool
add_executable(molstore_cli src/cli_ingest.cpp)
target_compile_options(molstore_cli PRIVATE ${MOLSTORE_CXX_FLAGS})
target_link_libraries(molstore_cli PRIVATE molstore_core)

# C++20 Unit Tests
if(MOLSTORE_BUILD_TESTS)
    add_executable(test_molstore_cpp tests/test_molstore_cpp.cpp)
    target_compile_options(test_molstore_cpp PRIVATE ${MOLSTORE_CXX_FLAGS})
    target_link_libraries(test_molstore_cpp PRIVATE molstore_core)
endif()

# pybind11 Python extension
if(MOLSTORE_BUILD_PYTHON)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE PYBIND11_RES
    )
    if(PYBIND11_RES EQUAL 0)
        list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
    endif()
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_molstore_cpp src/py_bindings.cpp)
    target_compile_options(_molstore_cpp PRIVATE ${MOLSTORE_CXX_FLAGS})
    target_link_libraries(_molstore_cpp PRIVATE molstore_core)
    set_target_properties(_molstore_cpp PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/molstore"
    )
endif()
