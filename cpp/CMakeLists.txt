# 设置 C++ 语言标准和头文件路径，并加载转换、测试与测速目标。

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
include_directories("${CMAKE_CURRENT_SOURCE_DIR}/include")
add_subdirectory(src/io)
add_subdirectory(src/tests)
add_subdirectory(src/benchmarks)
