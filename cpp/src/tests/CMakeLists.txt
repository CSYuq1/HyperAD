# 生成原生 C++ 测试入口，注册 ERX 和 RX 的正确性测试。

create_test_sourcelist(test_sources test_driver.cpp
    erx_replay_validation.cpp rx_decision_validation.cpp)
add_executable(hyperad_tests
    "${CMAKE_CURRENT_BINARY_DIR}/test_driver.cpp"
    ../erx/eigen_erx_detector.cpp
    ../erx/fixed_erx_baseline.cpp
    ../erx/runtime_erx_baseline.cpp
    ../rx/rx_threshold_scorer.cpp
    ../fixtures/rx/synthetic_rx_scan.cpp
    erx/erx_replay_validation.cpp
    rx/rx_decision_validation.cpp)

set_target_properties(hyperad_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
target_compile_options(hyperad_tests PRIVATE -march=native)
target_include_directories(hyperad_tests SYSTEM PRIVATE "${eigen_SOURCE_DIR}")

add_test(NAME erx_replay COMMAND hyperad_tests erx_replay_validation)
add_test(NAME rx_early_exit COMMAND hyperad_tests rx_decision_validation)
