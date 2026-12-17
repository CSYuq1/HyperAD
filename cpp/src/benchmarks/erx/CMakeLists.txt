# 通用吞吐矩阵与按优化方向组织的独立实验。
add_subdirectory(throughput)

if(HYPERAD_ERX_ENABLE_TRIALS)
    add_executable(erx_fp8 EXCLUDE_FROM_ALL storage/erx_fp8.cpp)
    target_link_libraries(erx_fp8 PRIVATE HyperAD::ErxFp8)
    set_property(TARGET erx_fp8 PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
    hyperad_enable_vectorization_report(erx_fp8)

    add_executable(erx_blocks EXCLUDE_FROM_ALL projection/erx_blocks.cpp)
    add_executable(erx_layout EXCLUDE_FROM_ALL projection/erx_layout.cpp)
    add_executable(erx_threads EXCLUDE_FROM_ALL projection/erx_threads.cpp)
    add_executable(erx_storage EXCLUDE_FROM_ALL storage/erx_storage.cpp)
    add_executable(erx_pipeline EXCLUDE_FROM_ALL pipeline/erx_pipeline.cpp)
    add_executable(erx_hybrid EXCLUDE_FROM_ALL pipeline/erx_hybrid.cpp)
    add_executable(erx_local41 EXCLUDE_FROM_ALL pipeline/erx_local41.cpp)
    add_executable(
        erx_normalization
        EXCLUDE_FROM_ALL
        normalization/erx_normalization.cpp
    )
    target_link_libraries(erx_normalization PRIVATE HyperAD::ErxNormalization)
    set_property(
        TARGET erx_normalization
        PROPERTY INTERPROCEDURAL_OPTIMIZATION ON
    )
    hyperad_enable_vectorization_report(erx_normalization)

    add_executable(erx_join EXCLUDE_FROM_ALL scheduling/erx_join.cpp)
    target_link_libraries(erx_join PRIVATE HyperAD::ErxJoin)
    set_property(TARGET erx_join PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
    hyperad_enable_vectorization_report(erx_join)

    add_executable(erx_ema EXCLUDE_FROM_ALL background/erx_ema.cpp)
    target_link_libraries(erx_ema PRIVATE HyperAD::ErxEma)
    set_property(TARGET erx_ema PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
    hyperad_enable_vectorization_report(erx_ema)

    add_executable(erx_fused EXCLUDE_FROM_ALL pipeline/erx_fused.cpp)
    add_executable(erx_smt EXCLUDE_FROM_ALL scheduling/erx_smt.cpp)
    add_executable(erx_prefetch EXCLUDE_FROM_ALL cache/erx_prefetch.cpp)

    foreach(
        target
        IN
        ITEMS
            erx_blocks
            erx_storage
            erx_threads
            erx_layout
            erx_pipeline
            erx_hybrid
            erx_local41
            erx_fused
            erx_prefetch
            erx_smt
    )
        target_link_libraries(
            ${target}
            PRIVATE HyperAD::Headers HyperAD::Native Eigen3::Eigen
        )
        set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
        hyperad_enable_vectorization_report(${target})
    endforeach()
    target_link_libraries(erx_storage PRIVATE HyperAD::ERX)
    target_link_libraries(erx_blocks PRIVATE HyperAD::ErxAot)
    target_link_libraries(erx_layout PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX)
    target_link_libraries(
        erx_local41
        PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX
    )
    target_link_libraries(
        erx_prefetch
        PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX
    )
    target_link_libraries(erx_smt PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX)
    target_link_libraries(erx_fused PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX)
    target_link_libraries(erx_hybrid PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX)
    target_link_libraries(
        erx_pipeline
        PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX
    )
    target_link_libraries(
        erx_threads
        PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX
    )
endif()
