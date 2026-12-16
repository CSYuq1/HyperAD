# 声明构建开关、实验维度和项目目标的公共要求。
option(BUILD_TESTING "Build HyperAD correctness tests" ON)
option(HYPERAD_BUILD_BENCHMARKS "Expose performance targets" ON)
option(
    HYPERAD_ERX_ENABLE_OPENMP
    "Expose Eigen ERX OpenMP throughput targets"
    OFF
)
option(
    HYPERAD_ERX_FULL_MATRIX
    "Expose all backend, LTO and native throughput comparisons"
    OFF
)
option(
    HYPERAD_ERX_ENABLE_AOT
    "Build fixed Beach D20 projection experiments"
    OFF
)
option(
    HYPERAD_ERX_ENABLE_TRIALS
    "Expose independent ERX block, storage and threading experiments"
    OFF
)
option(HYPERAD_ERX_ANALYZE_SIMD "Expose Eigen ERX disassembly targets" OFF)
# ERX_DIM 是现有构建缓存和回放脚本共同使用的公开键。
set(HYPERAD_DIMENSIONS
    5
    10
    20
    30
    40
    60
    80
)
set(HYPERAD_ERX_SIMD_DIM 20 CACHE STRING "ERX SIMD analysis dimension or full")
set_property(
    CACHE HYPERAD_ERX_SIMD_DIM
    PROPERTY STRINGS ${HYPERAD_DIMENSIONS} full
)
set(ERX_DIM 20 CACHE STRING "Projection dimension for ERX profiling")
set_property(CACHE ERX_DIM PROPERTY STRINGS ${HYPERAD_DIMENSIONS})

# 以下约束只作用于本项目，不改变第三方依赖和用户选择的构建类型。
add_library(hyperad_headers INTERFACE)
add_library(HyperAD::Headers ALIAS hyperad_headers)
target_compile_features(hyperad_headers INTERFACE cxx_std_26)
target_include_directories(
    hyperad_headers
    INTERFACE "${PROJECT_SOURCE_DIR}/cpp/include"
)

add_library(hyperad_native INTERFACE)
add_library(HyperAD::Native ALIAS hyperad_native)
target_compile_options(
    hyperad_native
    INTERFACE "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-march=native>"
)
