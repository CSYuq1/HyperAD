# 统一获取依赖。Eigen 只提供头文件，Tracy 按分析开关加载。
include(FetchContent)

include("${CMAKE_CURRENT_LIST_DIR}/dependencies/Eigen.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dependencies/Tracy.cmake")
