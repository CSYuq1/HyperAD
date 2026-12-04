# HyperAD 的语言要求、第三方依赖、公共库和构建选项统一在此声明。
cmake_minimum_required(VERSION 3.25)
project(HyperAD VERSION 0.1.0 LANGUAGES CXX)

include(FetchContent)
option(BUILD_TESTING "Build HyperAD correctness tests" ON)
option(HYPERAD_BUILD_BENCHMARKS "Expose performance targets" ON)
set(HYPERAD_DIMENSIONS 5 10 20 30 40 60 80)
set(ERX_DIM 20 CACHE STRING "Projection dimension for ERX profiling")
set_property(CACHE ERX_DIM PROPERTY STRINGS ${HYPERAD_DIMENSIONS})

# 固定到已验证的 Eigen 源码。仅使用头文件，避免载入 Eigen 自己的测试及安装规则。
set(HYPERAD_EIGEN_REVISION c7b9c4bc886e146132c85158f5a599b95ece92dd)
set(FETCHCONTENT_UPDATES_DISCONNECTED_EIGEN ON)
FetchContent_Declare(eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG "${HYPERAD_EIGEN_REVISION}"
        SOURCE_SUBDIR Eigen/src)
FetchContent_MakeAvailable(eigen)
add_library(Eigen3::Eigen INTERFACE IMPORTED)
target_include_directories(Eigen3::Eigen SYSTEM INTERFACE "${eigen_SOURCE_DIR}")

# 优先复用已校验的本地包。全新环境只在显式开启分析时下载 Tracy。
set(HYPERAD_TRACY_VERSION 0.15.0)
set(HYPERAD_TRACY_SHA256 3d57da54aa67d7875da1e8fecd0bd5957675cef73c27dd52bffb6ab8d290a5e6)
set(tracy_archive "https://codeload.github.com/wolfpld/tracy/tar.gz/refs/tags/v${HYPERAD_TRACY_VERSION}")
set(tracy_default OFF)
foreach (archive IN ITEMS "${PROJECT_BINARY_DIR}/tracy.tar.gz" "${PROJECT_SOURCE_DIR}/build/erx-tracy/tracy.tar.gz")
    if (EXISTS "${archive}")
        set(tracy_archive "${archive}")
        set(tracy_default ON)
        break()
    endif ()
endforeach ()
if (FETCHCONTENT_SOURCE_DIR_TRACY OR CMAKE_PROJECT_HyperAD_INCLUDE MATCHES "targets_tracy[.]cmake$")
    set(tracy_default ON)
endif ()
option(HYPERAD_ENABLE_TRACY "Expose Tracy profiling targets" ${tracy_default})

if (HYPERAD_ENABLE_TRACY AND HYPERAD_BUILD_BENCHMARKS)
    if (NOT ERX_DIM IN_LIST HYPERAD_DIMENSIONS)
        message(FATAL_ERROR "ERX_DIM must be one of: ${HYPERAD_DIMENSIONS}")
    endif ()
    set(TRACY_ENABLE ON)
    set(TRACY_STATIC ON)
    set(TRACY_ONLY_LOCALHOST ON)
    set(TRACY_NO_BROADCAST ON)
    set(TRACY_NO_SAMPLING ON)
    set(TRACY_NO_SYSTEM_TRACING ON)
    set(TRACY_NO_CONTEXT_SWITCH ON)
    set(TRACY_NO_CALLSTACK ON)
    FetchContent_Declare(tracy URL "${tracy_archive}" URL_HASH "SHA256=${HYPERAD_TRACY_SHA256}")
    FetchContent_MakeAvailable(tracy)
    set_property(DIRECTORY "${tracy_SOURCE_DIR}" PROPERTY EXCLUDE_FROM_ALL TRUE)

    # 深层探针只写构建树，普通 Eigen 目标保持原始头文件。
    set(EIGEN_ROOT "${eigen_SOURCE_DIR}")
    include(cpp/src/erx/instrument_eigen_tracy.cmake)
    add_library(HyperAD::EigenTracy INTERFACE IMPORTED)
    target_include_directories(HyperAD::EigenTracy SYSTEM INTERFACE "${PROJECT_BINARY_DIR}/instrumented")
endif ()

# 以下约束只作用于本项目，不改变第三方依赖和用户选择的构建类型。
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
add_library(hyperad_headers INTERFACE)
add_library(HyperAD::Headers ALIAS hyperad_headers)
target_compile_features(hyperad_headers INTERFACE cxx_std_26)
target_include_directories(hyperad_headers INTERFACE "${PROJECT_SOURCE_DIR}/cpp/include")

add_library(hyperad_native INTERFACE)
add_library(HyperAD::Native ALIAS hyperad_native)
target_compile_options(hyperad_native INTERFACE
        "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-march=native>")

# 正确性测试与普通回放共享相同编译选项的实现。吞吐矩阵按各自的 IPO 和 ISA 另行编译。
add_library(hyperad_erx STATIC EXCLUDE_FROM_ALL
        cpp/src/erx/eigen_erx_detector.cpp
        cpp/src/erx/fixed_erx_baseline.cpp
        cpp/src/erx/runtime_erx_baseline.cpp)
add_library(HyperAD::ERX ALIAS hyperad_erx)
target_link_libraries(hyperad_erx PUBLIC HyperAD::Headers Eigen3::Eigen HyperAD::Native)

add_library(hyperad_rx STATIC EXCLUDE_FROM_ALL cpp/src/rx/rx_threshold_scorer.cpp)
add_library(HyperAD::RX ALIAS hyperad_rx)
target_link_libraries(hyperad_rx PUBLIC HyperAD::Headers HyperAD::Native)

add_library(hyperad_rx_fixture STATIC EXCLUDE_FROM_ALL cpp/src/fixtures/rx/synthetic_rx_scan.cpp)
add_library(HyperAD::RxFixture ALIAS hyperad_rx_fixture)
target_link_libraries(hyperad_rx_fixture PUBLIC HyperAD::Headers HyperAD::Native)

if (BUILD_TESTING)
    enable_testing()
endif ()
add_subdirectory(cpp)
