# 兼容早期通过 CMAKE_PROJECT_HyperAD_INCLUDE 加载本文件的构建缓存。
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL "${PROJECT_SOURCE_DIR}/cpp")
    return()
endif()
include_guard(GLOBAL)

# 独立链接分析实现，避免混入未埋点的同名检测器。
add_custom_target(hyperad_tracy)
function(add_profile_target target)
    add_executable(${target} EXCLUDE_FROM_ALL ${ARGN})
    target_link_libraries(${target} PRIVATE HyperAD::Headers HyperAD::Native)
    target_compile_options(${target} PRIVATE
        "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-fno-omit-frame-pointer>")
    set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    add_dependencies(hyperad_tracy ${target})
endfunction()

set(replay src/benchmarks/erx/throughput/erx_throughput_tracy.cpp)
add_profile_target(erx_eigen_tracy "${replay}")
add_profile_target(erx_eigen_runtime_tracy "${replay}" src/erx/eigen_erx_detector_tracy.cpp)
add_profile_target(erx_manual_tracy "${replay}")
add_profile_target(erx_manual_runtime_tracy "${replay}" src/erx/runtime_erx_baseline_tracy.cpp)
add_profile_target(erx_percentiles "${replay}")
add_profile_target(rx_threshold_tracy
    src/benchmarks/rx/rx_early_exit_benchmark_tracy.cpp
    src/benchmarks/rx/rx_early_exit_benchmark.cpp
    src/rx/rx_threshold_scorer_tracy.cpp)
target_link_libraries(rx_threshold_tracy PRIVATE HyperAD::RxFixture Tracy::TracyClient)

foreach(target IN ITEMS erx_eigen_tracy erx_eigen_runtime_tracy erx_manual_tracy
                        erx_manual_runtime_tracy erx_percentiles)
    target_compile_definitions(${target} PRIVATE ERX_DIM=${ERX_DIM})
    if(NOT target STREQUAL "erx_percentiles")
        target_link_libraries(${target} PRIVATE Tracy::TracyClient)
    endif()
endforeach()
foreach(target IN ITEMS erx_eigen_tracy erx_eigen_runtime_tracy erx_percentiles)
    target_link_libraries(${target} PRIVATE HyperAD::EigenTracy)
endforeach()
target_compile_definitions(erx_eigen_runtime_tracy PRIVATE ERX_RUNTIME)
target_compile_definitions(erx_manual_tracy PRIVATE ERX_MANUAL)
target_compile_definitions(erx_manual_runtime_tracy PRIVATE ERX_MANUAL ERX_RUNTIME)
if(ERX_DIM EQUAL 5)
    target_sources(erx_manual_tracy PRIVATE src/erx/fixed_erx_baseline_tracy.cpp)
endif()
