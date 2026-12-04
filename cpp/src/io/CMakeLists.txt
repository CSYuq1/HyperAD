# 独立的输入格式转换工具。
add_executable(erx_convert_scan convert_scan.cpp)
target_link_libraries(erx_convert_scan PRIVATE HyperAD::Headers)
