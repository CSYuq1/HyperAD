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
    add_library(hyperad_erx_fp8 OBJECT EXCLUDE_FROM_ALL fp8_erx.cpp)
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
