# 生成原生测试入口，分别注册 ERX 和 RX 正确性测试。
create_test_sourcelist(
    test_sources
    test_driver.cpp
    erx_replay_validation.cpp
    rx_decision_validation.cpp
)
add_executable(
    hyperad_tests
    "${CMAKE_CURRENT_BINARY_DIR}/test_driver.cpp"
    erx/erx_replay_validation.cpp
    rx/rx_decision_validation.cpp
)
target_link_libraries(
    hyperad_tests
    PRIVATE HyperAD::ERX HyperAD::RX HyperAD::RxFixture
)

add_test(NAME erx_replay COMMAND hyperad_tests erx_replay_validation)
add_test(NAME rx_early_exit COMMAND hyperad_tests rx_decision_validation)
