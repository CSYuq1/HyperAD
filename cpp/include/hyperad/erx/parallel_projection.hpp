// 只并行当前行内独立的像素投影，背景更新、分解及评分继续串行。
#pragma once

#include "aot_d20.hpp"
#include <Eigen/SparseCore>
#include <omp.h>
#include <cstddef>

namespace hyperad::detail {
struct SparseD20 : AotD20 {
    // 使用同一冻结矩阵做普通 Eigen 稀疏乘法，首次调用在预热期间。
    static void apply(const double* x, double* y, std::size_t pixels) {
        using Dense = Eigen::Matrix<double, 20, 108, Eigen::RowMajor>;
        static const Eigen::SparseMatrix<double, Eigen::RowMajor> matrix =
            Eigen::Map<const Dense>{weights.data()}.sparseView();
        const auto n = static_cast<Eigen::Index>(pixels);
        Eigen::Map<Eigen::MatrixXd>{y, 20, n}.noalias() =
            matrix * Eigen::Map<const Eigen::MatrixXd>{x, 108, n};
    }
};

template<class Kernel>
struct ParallelProjection : Kernel {
    // 记录实际进入本行投影的团队大小，便于识别运行时限制。
    static inline thread_local int workers = 0;

    // 依实际线程数划分连续区间，线程数不必整除行宽。
    static void apply(const double* x, double* y, std::size_t pixels) {
        #pragma omp parallel
        {
            const int id = omp_get_thread_num();
            const int n = omp_get_num_threads();
            if (id == 0) workers = n;
            const auto first = pixels * id / n;
            const auto end = pixels * (id + 1) / n;
            if (first < end) Kernel::apply(x + first * 108, y + first * 20, end - first);
        }
    }
};
} // namespace hyperad::detail
