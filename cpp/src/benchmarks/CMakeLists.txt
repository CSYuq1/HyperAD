# 为每个回放程序生成入口，测速目标只在显式请求时构建。
function(add_hyperad_benchmark target)
    set(driver "${CMAKE_CURRENT_BINARY_DIR}/${target}_driver.cpp")
    file(
        GENERATE OUTPUT "${driver}"
        CONTENT
            "int ${target}(int, char**);
int main(int argc, char** argv) { return ${target}(argc, argv); }
"
    )
    add_executable(${target} EXCLUDE_FROM_ALL "${driver}" ${ARGN})
endfunction()

add_hyperad_benchmark(erx_replay_benchmark
    erx/erx_replay_benchmark.cpp erx/fixed_dimension_replay.cpp
)
target_link_libraries(erx_replay_benchmark PRIVATE HyperAD::ERX)
hyperad_enable_vectorization_report(erx_replay_benchmark)

add_hyperad_benchmark(rx_early_exit_benchmark rx/rx_early_exit_benchmark.cpp)
target_link_libraries(
    rx_early_exit_benchmark
    PRIVATE HyperAD::RX HyperAD::RxFixture
)

add_subdirectory(erx/throughput)

if(HYPERAD_ERX_ANALYZE_SIMD)
    add_subdirectory(erx/simd)
endif()

if(HYPERAD_ENABLE_TRACY)
    include(TracyTargets.cmake)
endif()
