# 工具与生成文件只属于可选的 AOT 实验，生成头供测试和吞吐量程序共享。
add_executable(erx_generate_projection generate_projection.cpp)
target_link_libraries(erx_generate_projection PRIVATE HyperAD::Headers)

set(projection_header "${CMAKE_CURRENT_BINARY_DIR}/aot_d20.hpp")
add_custom_command(
    OUTPUT "${projection_header}"
    COMMAND erx_generate_projection "${projection_header}"
    DEPENDS erx_generate_projection
    VERBATIM
)
add_library(hyperad_erx_aot INTERFACE "${projection_header}")
add_library(HyperAD::ErxAot ALIAS hyperad_erx_aot)
target_include_directories(
    hyperad_erx_aot
    INTERFACE "${CMAKE_CURRENT_BINARY_DIR}"
)
