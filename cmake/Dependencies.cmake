# 统一获取依赖。Eigen 只提供头文件，Tracy 按分析开关加载。
include(FetchContent)

include("${CMAKE_CURRENT_LIST_DIR}/dependencies/Eigen.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dependencies/Tracy.cmake")

if(
    HYPERAD_ERX_ENABLE_TRIALS
    OR (HYPERAD_BUILD_BENCHMARKS AND HYPERAD_ERX_ENABLE_OPENMP)
)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()
