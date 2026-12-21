cmake_minimum_required(VERSION 3.20)

project(physics_digital_twin_sysid
    VERSION 1.0.0
    DESCRIPTION "Multi-Domain Physical Modeling, Adaptive ODE Solver & Online System Identification"
    LANGUAGES CXX
)

# ------------------------------------------------------------------------------
# Build Options
# ------------------------------------------------------------------------------
option(TWIN_BUILD_TESTS "Build GoogleTest unit test suite" ON)
option(TWIN_ENABLE_WARNINGS "Enable strict compiler warning flags" ON)
option(TWIN_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on project targets" OFF)
option(TWIN_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer (GCC/Clang)" OFF)

# ------------------------------------------------------------------------------
# Global C++20 Standard Configuration
# ------------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Export compile_commands.json for static analysis and IDE tooling
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ------------------------------------------------------------------------------
# Third-Party Dependencies (Eigen3 & GoogleTest via FetchContent with local fallback)
# ------------------------------------------------------------------------------
# Prevent reading/writing CMake's user package registry so builds remain isolated
set(CMAKE_FIND_USE_PACKAGE_REGISTRY OFF)
set(CMAKE_EXPORT_NO_PACKAGE_REGISTRY ON)

include(FetchContent)

find_package(Eigen3 3.4 QUIET NO_MODULE NO_CMAKE_PACKAGE_REGISTRY)
if(NOT Eigen3_FOUND)
    set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING_SAVED "${BUILD_TESTING}")
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

    FetchContent_Declare(
        eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG        3.4.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(eigen)

    if(TARGET eigen)
        get_target_property(_eigen_inc eigen INTERFACE_INCLUDE_DIRECTORIES)
        if(_eigen_inc)
            set_target_properties(eigen PROPERTIES
                INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_eigen_inc}"
            )
        endif()
    endif()

    if(DEFINED BUILD_TESTING_SAVED)
        set(BUILD_TESTING "${BUILD_TESTING_SAVED}" CACHE BOOL "" FORCE)
    else()
        unset(BUILD_TESTING CACHE)
    endif()
endif()

# ------------------------------------------------------------------------------
# Core Header-Only Library Target: twin::core
# ------------------------------------------------------------------------------
add_library(twin_core INTERFACE)
add_library(twin::core ALIAS twin_core)

target_compile_features(twin_core INTERFACE cxx_std_20)
target_include_directories(twin_core
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(twin_core INTERFACE Eigen3::Eigen)

# ------------------------------------------------------------------------------
# Project-Specific Compiler Warnings & Sanitizers (isolated from third-party deps)
# ------------------------------------------------------------------------------
add_library(twin_build_options INTERFACE)

if(TWIN_ENABLE_WARNINGS)
    if(MSVC)
        target_compile_options(twin_build_options INTERFACE /W4 /permissive-)
        if(TWIN_WARNINGS_AS_ERRORS)
            target_compile_options(twin_build_options INTERFACE /WX)
        endif()
    else()
        target_compile_options(twin_build_options INTERFACE
            -Wall
            -Wextra
            -Wpedantic
            -Wshadow
            -Wnon-virtual-dtor
            -Wold-style-cast
        )
        if(TWIN_WARNINGS_AS_ERRORS)
            target_compile_options(twin_build_options INTERFACE -Werror)
        endif()
    endif()
endif()

if(TWIN_ENABLE_SANITIZERS AND NOT MSVC)
    target_compile_options(twin_build_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(twin_build_options INTERFACE -fsanitize=address,undefined)
endif()

# ------------------------------------------------------------------------------
# CLI Benchmark Executable: twin_benchmark
# ------------------------------------------------------------------------------
add_executable(twin_benchmark cpp/src/main_twin_benchmark.cpp)
target_link_libraries(twin_benchmark
    PRIVATE
        twin::core
        twin_build_options
)

# ------------------------------------------------------------------------------
# Unit Tests (GoogleTest + CTest)
# ------------------------------------------------------------------------------
if(TWIN_BUILD_TESTS)
    enable_testing()

    find_package(GTest 1.14 QUIET NO_CMAKE_PACKAGE_REGISTRY)
    if(NOT GTest_FOUND)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)

        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG        v1.14.0
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()

    include(GoogleTest)

    function(twin_add_test TARGET_NAME SOURCE_FILE)
        add_executable(${TARGET_NAME} ${SOURCE_FILE})
        target_link_libraries(${TARGET_NAME}
            PRIVATE
                twin::core
                twin_build_options
                GTest::gtest_main
        )
        gtest_discover_tests(${TARGET_NAME} DISCOVERY_TIMEOUT 30)
    endfunction()

    twin_add_test(test_types cpp/tests/test_types.cpp)
    twin_add_test(test_ode23_solver cpp/tests/test_ode23_solver.cpp)
    twin_add_test(test_plants cpp/tests/test_plants.cpp)
    twin_add_test(test_chirp_analyzer cpp/tests/test_chirp_analyzer.cpp)
    twin_add_test(test_sysid cpp/tests/test_sysid.cpp)

    # End-to-end CLI benchmark smoke test writing CSV artifacts into build/benchmark_test_out
    add_test(
        NAME BenchmarkE2E.GeneratesAllCSVArtifacts
        COMMAND twin_benchmark "${CMAKE_CURRENT_BINARY_DIR}/benchmark_test_out"
    )
endif()
