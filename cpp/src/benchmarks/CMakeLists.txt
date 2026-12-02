create_test_sourcelist(test_sources test_driver.cpp erx_replay_benchmark.cpp rx_early_exit_benchmark.cpp)
add_executable(hyperad_tests
    "${CMAKE_CURRENT_BINARY_DIR}/test_driver.cpp"
    ../erx/eigen_erx_detector.cpp
    ../rx/rx_threshold_scorer.cpp
    erx/erx_replay_benchmark.cpp
    erx/fixed_dimension_replay.cpp
    erx/fixed_erx_baseline.cpp
    erx/runtime_erx_baseline.cpp
    rx/rx_early_exit_benchmark.cpp
    rx/rx_latency_measurement.cpp
    rx/rx_decision_validation.cpp
    rx/synthetic_rx_scan.cpp)

set_target_properties(hyperad_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
target_compile_options(hyperad_tests PRIVATE -march=native)
target_include_directories(hyperad_tests SYSTEM PRIVATE "${eigen_SOURCE_DIR}")

find_program(TEST_PYTHON NAMES python3 python HINTS "${PROJECT_SOURCE_DIR}/.venv/bin" REQUIRED)
add_test(NAME erx_python_parity COMMAND "${TEST_PYTHON}"
    "${PROJECT_SOURCE_DIR}/python/test_speed/verify_cpp_erx.py"
    --binary $<TARGET_FILE:hyperad_tests> --compare --dims 1 3 5 --repeats 1)
add_test(NAME rx_early_exit COMMAND hyperad_tests rx_early_exit_benchmark 13 31)

add_subdirectory(erx/throughput)
