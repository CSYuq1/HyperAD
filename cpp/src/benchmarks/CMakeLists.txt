# 生成独立的 ERX 回放和 RX 提前退出测速程序，并加载 ERX 吞吐量目标。

function(add_hyperad_benchmark target)
    set(driver "${CMAKE_CURRENT_BINARY_DIR}/${target}_driver.cpp")
    file(GENERATE OUTPUT "${driver}" CONTENT
"int ${target}(int, char**);
int main(int argc, char** argv) { return ${target}(argc, argv); }
")
    add_executable(${target} EXCLUDE_FROM_ALL "${driver}" ${ARGN})
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
    target_compile_options(${target} PRIVATE -march=native)
endfunction()

add_hyperad_benchmark(erx_replay_benchmark
    ../erx/eigen_erx_detector.cpp
    ../erx/fixed_erx_baseline.cpp
    ../erx/runtime_erx_baseline.cpp
    erx/erx_replay_benchmark.cpp
    erx/fixed_dimension_replay.cpp)
target_include_directories(erx_replay_benchmark SYSTEM PRIVATE "${eigen_SOURCE_DIR}")

add_hyperad_benchmark(rx_early_exit_benchmark
    ../rx/rx_threshold_scorer.cpp
    ../fixtures/rx/synthetic_rx_scan.cpp
    rx/rx_early_exit_benchmark.cpp)

add_subdirectory(erx/throughput)
