cmake_minimum_required(VERSION 3.25)
project(HyperAD LANGUAGES CXX)

include(FetchContent)
FetchContent_Declare(eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG origin/master
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR Eigen/src)  # 只取头文件
FetchContent_MakeAvailable(eigen)

enable_testing()
create_test_sourcelist(test_sources test_driver.cpp erx_replay_benchmark.cpp rx_early_exit_benchmark.cpp)
add_executable(hyperad_tests
    "${CMAKE_CURRENT_BINARY_DIR}/test_driver.cpp"
    cpp/src/erx/eigen_erx_detector.cpp
    cpp/src/rx/rx_threshold_scorer.cpp
    cpp/src/benchmarks/erx/erx_replay_benchmark.cpp
    cpp/src/benchmarks/erx/fixed_dimension_replay.cpp
    cpp/src/benchmarks/erx/fixed_erx_baseline.cpp
    cpp/src/benchmarks/erx/runtime_erx_baseline.cpp
    cpp/src/benchmarks/rx/rx_early_exit_benchmark.cpp
    cpp/src/benchmarks/rx/rx_latency_measurement.cpp
    cpp/src/benchmarks/rx/rx_decision_validation.cpp
    cpp/src/benchmarks/rx/synthetic_rx_scan.cpp)

target_compile_features(hyperad_tests PRIVATE cxx_std_26)
set_target_properties(hyperad_tests PROPERTIES CXX_EXTENSIONS OFF)
target_compile_options(hyperad_tests PRIVATE -march=native)
target_include_directories(hyperad_tests PRIVATE cpp/include)
target_include_directories(hyperad_tests SYSTEM PRIVATE "${eigen_SOURCE_DIR}")

find_program(TEST_PYTHON NAMES python3 python HINTS "${PROJECT_SOURCE_DIR}/.venv/bin" REQUIRED)
add_test(NAME erx_python_parity COMMAND "${TEST_PYTHON}"
    "${PROJECT_SOURCE_DIR}/python/test_speed/verify_cpp_erx.py"
    --binary $<TARGET_FILE:hyperad_tests> --compare --dims 1 3 5 --repeats 1)
add_test(NAME rx_early_exit COMMAND hyperad_tests rx_early_exit_benchmark 13 31)
