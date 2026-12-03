# 构建独立的高光谱扫描转换工具。

add_executable(erx_convert_scan convert_scan.cpp)
set_target_properties(erx_convert_scan PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
