// 区分 Eigen 自身的 OpenMP 策略和显式按像素分区，线程数由 OMP_NUM_THREADS 指定。
#include "hyperad/benchmarks/erx/trial.hpp"
#include "hyperad/erx/eigen_erx_detector.hpp"
#include "hyperad/erx/projection/parallel_projection.hpp"
#include <iostream>
#include <omp.h>

// 输出实际进入投影的团队大小。
template<class Kernel>
void parallel(const hyperad::benchmarks::Trial& trial, const char* name) {
    using Projection = hyperad::detail::ParallelProjection<Kernel>;
    trial.run<hyperad::detail::FixedEigenErx<20, Projection>>(name);
    std::cerr << name << " projection team = " << Projection::workers << '\n';
}

// Eigen 原生路径允许内部并行，显式分区时禁用嵌套的 Eigen 并行。
int main(int argc, char** argv) try {
    using namespace hyperad::detail;
    const hyperad::benchmarks::Trial trial{argc, argv};
    omp_set_dynamic(0);
    std::cerr << "Eigen thread limit = " << Eigen::nbThreads() << '\n';
    trial.run<FixedEigenErx<20>>("eigen_native");
    Eigen::setNbThreads(1);
    parallel<SparseD20>(trial, "eigen_split");
    parallel<AotPixelD20>(trial, "pixel_split");
    parallel<AotD20>(trial, "direct_split");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
