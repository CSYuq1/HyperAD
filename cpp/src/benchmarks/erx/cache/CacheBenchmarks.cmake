# 三种回放共用融合 SIMD 实现，保留原吞吐实验的本机指令集和 IPO 设置。
foreach(target IN ITEMS erx_cache_window erx_hot_smt erx_owner)
    add_executable(
        ${target}
        EXCLUDE_FROM_ALL
        "${CMAKE_CURRENT_LIST_DIR}/${target}.cpp"
    )
    target_link_libraries(${target} PRIVATE HyperAD::ErxCache)
    set_target_properties(
        ${target}
        PROPERTIES
            CXX_EXTENSIONS OFF
            INTERPROCEDURAL_OPTIMIZATION ON
            RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
    )
    hyperad_enable_vectorization_report(${target})
endforeach()
