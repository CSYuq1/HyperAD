# 正确性测试和普通回放共用 ERX 库。吞吐矩阵按各组合单独编译。
add_library(
    hyperad_erx
    STATIC
    EXCLUDE_FROM_ALL
    eigen/eigen_erx_detector.cpp
    baseline/fixed_erx_baseline.cpp
    baseline/runtime_erx_baseline.cpp
)
add_library(HyperAD::ERX ALIAS hyperad_erx)
target_link_libraries(
    hyperad_erx
    PUBLIC HyperAD::Headers Eigen3::Eigen HyperAD::Native
)
hyperad_enable_vectorization_report(hyperad_erx)

if(HYPERAD_ERX_ENABLE_AOT OR HYPERAD_ERX_ENABLE_TRIALS)
    add_subdirectory(aot)
endif()

if(HYPERAD_ERX_ENABLE_TRIALS)
    add_library(hyperad_erx_normalization INTERFACE)
    add_library(HyperAD::ErxNormalization ALIAS hyperad_erx_normalization)
    target_sources(
        hyperad_erx_normalization
        INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/normalization/score_stream.cpp"
    )
    target_link_libraries(
        hyperad_erx_normalization
        INTERFACE
            HyperAD::Headers
            HyperAD::Native
            Eigen3::Eigen
            HyperAD::ErxAot
            OpenMP::OpenMP_CXX
    )

    add_library(hyperad_erx_join INTERFACE)
    add_library(HyperAD::ErxJoin ALIAS hyperad_erx_join)
    target_sources(
        hyperad_erx_join
        INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/scheduling/join.cpp"
    )
    target_link_libraries(
        hyperad_erx_join
        INTERFACE
            HyperAD::Headers
            HyperAD::Native
            Eigen3::Eigen
            HyperAD::ErxAot
            OpenMP::OpenMP_CXX
    )

    add_library(hyperad_erx_ema INTERFACE)
    add_library(HyperAD::ErxEma ALIAS hyperad_erx_ema)
    target_sources(
        hyperad_erx_ema
        INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/background/ema.cpp"
    )
    target_link_libraries(
        hyperad_erx_ema
        INTERFACE
            HyperAD::Headers
            HyperAD::Native
            Eigen3::Eigen
            HyperAD::ErxAot
            OpenMP::OpenMP_CXX
    )

    # 让测试和测速分别以各自的 IPO 与诊断设置编译缓存算法。
    add_library(hyperad_erx_cache INTERFACE)
    add_library(HyperAD::ErxCache ALIAS hyperad_erx_cache)
    target_sources(
        hyperad_erx_cache
        INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/cache/cache_pipeline.cpp"
    )
    target_link_libraries(
        hyperad_erx_cache
        INTERFACE
            HyperAD::Headers
            HyperAD::Native
            Eigen3::Eigen
            HyperAD::ErxAot
            OpenMP::OpenMP_CXX
    )

    add_library(hyperad_erx_fp8 OBJECT EXCLUDE_FROM_ALL storage/fp8_erx.cpp)
    add_library(HyperAD::ErxFp8 ALIAS hyperad_erx_fp8)
    target_link_libraries(
        hyperad_erx_fp8
        PUBLIC HyperAD::Headers HyperAD::Native
    )
    set_property(
        TARGET hyperad_erx_fp8
        PROPERTY INTERPROCEDURAL_OPTIMIZATION ON
    )
    hyperad_enable_vectorization_report(hyperad_erx_fp8)
endif()
