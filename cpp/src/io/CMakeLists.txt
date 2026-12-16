# 独立的输入格式转换工具。
add_executable(erx_convert_scan convert_scan.cpp)
target_link_libraries(erx_convert_scan PRIVATE HyperAD::Headers)

if(HYPERAD_ERX_ENABLE_TRIALS)
    add_executable(erx_beach_variants EXCLUDE_FROM_ALL beach_variants.cpp)
    target_link_libraries(erx_beach_variants PRIVATE HyperAD::Headers)
endif()
