# 用独立的 C++ 测试对照完整输入与循环窗口的逐像素分数。
add_executable(
    erx_cache_validation
    "${CMAKE_CURRENT_LIST_DIR}/cache_validation.cpp"
)
target_link_libraries(erx_cache_validation PRIVATE HyperAD::ErxCache)
set_target_properties(
    erx_cache_validation
    PROPERTIES
        CXX_EXTENSIONS OFF
        RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
)
add_test(NAME erx_cache_parity COMMAND erx_cache_validation)
set_tests_properties(erx_cache_parity PROPERTIES TIMEOUT 30)
