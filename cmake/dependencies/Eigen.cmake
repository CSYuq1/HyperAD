# 固定到已验证的 Eigen 源码。仅使用头文件，避免载入 Eigen 自己的测试及安装规则。
set(HYPERAD_EIGEN_REVISION c7b9c4bc886e146132c85158f5a599b95ece92dd)
set(FETCHCONTENT_UPDATES_DISCONNECTED_EIGEN ON)
FetchContent_Declare(
    eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG "${HYPERAD_EIGEN_REVISION}"
    SOURCE_SUBDIR Eigen/src
)
FetchContent_MakeAvailable(eigen)
add_library(Eigen3::Eigen INTERFACE IMPORTED)
target_include_directories(Eigen3::Eigen SYSTEM INTERFACE "${eigen_SOURCE_DIR}")
