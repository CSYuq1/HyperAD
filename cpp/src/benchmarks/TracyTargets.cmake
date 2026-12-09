# 独立链接分析实现，避免混入未埋点的同名检测器。
add_custom_target(hyperad_tracy)
function(add_profile_target target)
    add_executable(${target} EXCLUDE_FROM_ALL ${ARGN})
    target_link_libraries(${target} PRIVATE HyperAD::Headers HyperAD::Native)
    target_compile_options(
        ${target}
        PRIVATE
            "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-fno-omit-frame-pointer>"
    )
    set_property(
        TARGET ${target}
        PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE
    )
    add_dependencies(hyperad_tracy ${target})
endfunction()

set(replay erx/throughput/erx_throughput_tracy.cpp)
add_profile_target(erx_eigen_tracy "${replay}")
add_profile_target(
    erx_eigen_runtime_tracy
    "${replay}"
    ../erx/eigen/eigen_erx_detector_tracy.cpp
)
add_profile_target(erx_manual_tracy "${replay}")
add_profile_target(
    erx_manual_runtime_tracy
    "${replay}"
    ../erx/baseline/runtime_erx_baseline_tracy.cpp
)
add_profile_target(erx_percentiles "${replay}")
add_profile_target(rx_threshold_tracy
    rx/rx_early_exit_benchmark_tracy.cpp
    rx/rx_early_exit_benchmark.cpp
    ../rx/rx_threshold_scorer_tracy.cpp
)
target_link_libraries(
    rx_threshold_tracy
    PRIVATE HyperAD::RxFixture Tracy::TracyClient
)

foreach(
    target
    IN
    ITEMS
        erx_eigen_tracy
        erx_eigen_runtime_tracy
        erx_manual_tracy
        erx_manual_runtime_tracy
        erx_percentiles
)
    target_compile_definitions(${target} PRIVATE ERX_DIM=${ERX_DIM})
    hyperad_enable_vectorization_report(${target})
endforeach()
# 先声明 Eigen 头文件，保持原有头文件搜索顺序。
target_link_libraries(
    erx_eigen_tracy
    PRIVATE HyperAD::EigenTracy Tracy::TracyClient
)
target_link_libraries(
    erx_eigen_runtime_tracy
    PRIVATE HyperAD::EigenTracy Tracy::TracyClient
)
target_link_libraries(erx_percentiles PRIVATE HyperAD::EigenTracy)
target_link_libraries(erx_manual_tracy PRIVATE Tracy::TracyClient)
target_link_libraries(erx_manual_runtime_tracy PRIVATE Tracy::TracyClient)
target_compile_definitions(erx_eigen_runtime_tracy PRIVATE ERX_RUNTIME)
target_compile_definitions(erx_manual_tracy PRIVATE ERX_MANUAL)
target_compile_definitions(
    erx_manual_runtime_tracy
    PRIVATE ERX_MANUAL ERX_RUNTIME
)
if(ERX_DIM EQUAL 5)
    target_sources(
        erx_manual_tracy
        PRIVATE ../erx/baseline/fixed_erx_baseline_tracy.cpp
    )
endif()
