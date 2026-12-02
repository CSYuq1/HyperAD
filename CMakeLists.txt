cmake_minimum_required(VERSION 3.25)
project(HyperAD LANGUAGES CXX)

include(FetchContent)
set(FETCHCONTENT_UPDATES_DISCONNECTED_EIGEN ON)  # 首次拉取，后续配置复用当前检出。
FetchContent_Declare(eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG origin/master
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR Eigen/src)  # 只取头文件
FetchContent_MakeAvailable(eigen)

enable_testing()
add_subdirectory(cpp)
