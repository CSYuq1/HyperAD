# 组织 C++ 模块，这两个默认值只作用于本项目的 C++ 目标。
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

add_subdirectory(src/erx)
add_subdirectory(src/rx)
add_subdirectory(src/fixtures/rx)
add_subdirectory(src/io)

if(BUILD_TESTING)
    add_subdirectory(src/tests)
endif()

if(HYPERAD_BUILD_BENCHMARKS)
    add_subdirectory(src/benchmarks)
endif()
