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

if(HYPERAD_ERX_ENABLE_AOT)
    add_executable(erx_aot_validation erx/aot_validation.cpp)
    target_link_libraries(
        erx_aot_validation
        PRIVATE HyperAD::ErxAot HyperAD::Headers HyperAD::Native Eigen3::Eigen
    )
    add_test(NAME erx_aot_projection COMMAND erx_aot_validation)
endif()

if(HYPERAD_ERX_ENABLE_TRIALS)
    add_executable(erx_trials_validation erx/trials_validation.cpp)
    target_link_libraries(
        erx_trials_validation
        PRIVATE
            HyperAD::ErxAot
            HyperAD::Headers
            HyperAD::Native
            Eigen3::Eigen
            OpenMP::OpenMP_CXX
    )
    add_test(NAME erx_trials COMMAND erx_trials_validation)
    add_executable(erx_beach_validation erx/beach_validation.cpp)
    target_link_libraries(
        erx_beach_validation
        PRIVATE HyperAD::ErxFp8 HyperAD::ErxAot Eigen3::Eigen OpenMP::OpenMP_CXX
    )
    set_property(
        TARGET erx_beach_validation
        PROPERTY INTERPROCEDURAL_OPTIMIZATION ON
    )
    add_test(NAME erx_beach COMMAND erx_beach_validation)
    add_executable(erx_pipeline_validation erx/pipeline/pipeline_validation.cpp)
    target_link_libraries(
        erx_pipeline_validation
        PRIVATE
            HyperAD::ErxAot
            HyperAD::Headers
            HyperAD::Native
            Eigen3::Eigen
            OpenMP::OpenMP_CXX
    )
    add_test(NAME erx_pipeline_parity COMMAND erx_pipeline_validation)
    set_tests_properties(erx_pipeline_parity PROPERTIES TIMEOUT 30)
    add_executable(erx_hybrid_validation erx/pipeline/hybrid_validation.cpp)
    target_link_libraries(
        erx_hybrid_validation
        PRIVATE
            HyperAD::ErxAot
            HyperAD::Headers
            HyperAD::Native
            Eigen3::Eigen
            OpenMP::OpenMP_CXX
    )
    add_test(NAME erx_hybrid_parity COMMAND erx_hybrid_validation)
    set_tests_properties(erx_hybrid_parity PROPERTIES TIMEOUT 30)
    add_executable(erx_local41_validation erx/pipeline/local41_validation.cpp)
    target_link_libraries(
        erx_local41_validation
        PRIVATE
            HyperAD::ErxAot
            HyperAD::Headers
            HyperAD::Native
            Eigen3::Eigen
            OpenMP::OpenMP_CXX
    )
    add_test(NAME erx_local41_parity COMMAND erx_local41_validation)
    set_tests_properties(erx_local41_parity PROPERTIES TIMEOUT 30)
    add_executable(
        erx_normalization_validation
        erx/normalization/normalization_validation.cpp
    )
    target_link_libraries(
        erx_normalization_validation
        PRIVATE HyperAD::ErxNormalization
    )
    add_test(NAME erx_normalization_parity COMMAND erx_normalization_validation)
    set_tests_properties(erx_normalization_parity PROPERTIES TIMEOUT 60)

    add_executable(erx_join_validation erx/scheduling/join_validation.cpp)
    target_link_libraries(erx_join_validation PRIVATE HyperAD::ErxJoin)
    add_test(NAME erx_join_parity COMMAND erx_join_validation)
    set_tests_properties(erx_join_parity PROPERTIES TIMEOUT 60)

    add_executable(erx_ema_validation erx/background/ema_validation.cpp)
    target_link_libraries(erx_ema_validation PRIVATE HyperAD::ErxEma)
    add_test(NAME erx_ema_parity COMMAND erx_ema_validation)
    set_tests_properties(erx_ema_parity PROPERTIES TIMEOUT 60)

    add_executable(erx_fused_validation erx/pipeline/fused_validation.cpp)
    target_link_libraries(
        erx_fused_validation
        PRIVATE
            HyperAD::ErxAot
            HyperAD::Headers
            HyperAD::Native
            Eigen3::Eigen
            OpenMP::OpenMP_CXX
    )
    add_test(NAME erx_fused_parity COMMAND erx_fused_validation)
    set_tests_properties(erx_fused_parity PROPERTIES TIMEOUT 30)
    add_executable(erx_prefetch_validation erx/cache/prefetch_validation.cpp)
    target_link_libraries(
        erx_prefetch_validation
        PRIVATE
            HyperAD::ErxAot
            HyperAD::Headers
            HyperAD::Native
            Eigen3::Eigen
            OpenMP::OpenMP_CXX
    )
    add_test(NAME erx_prefetch_parity COMMAND erx_prefetch_validation)
    set_tests_properties(erx_prefetch_parity PROPERTIES TIMEOUT 30)
    add_executable(erx_smt_validation erx/scheduling/smt_validation.cpp)
    target_link_libraries(
        erx_smt_validation
        PRIVATE
            HyperAD::ErxAot
            HyperAD::Headers
            HyperAD::Native
            Eigen3::Eigen
            OpenMP::OpenMP_CXX
    )
    add_test(NAME erx_smt_parity COMMAND erx_smt_validation)
    set_tests_properties(erx_smt_parity PROPERTIES TIMEOUT 30)
endif()
