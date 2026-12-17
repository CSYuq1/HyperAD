// 对照相同 Beach 光谱、权重和下游 ERX 在不同内存布局上的回放性能。
#include "hyperad/benchmarks/erx/trial.hpp"
#include "hyperad/erx/projection/bil_projection.hpp"
#include "hyperad/erx/eigen_erx_detector.hpp"
#include "hyperad/erx/projection/parallel_projection.hpp"
#include "hyperad/io/beach.hpp"
#include <iostream>
#include <omp.h>

// BIL 文件已在离线阶段转置。与旧回放一样，计时前展开为 double。
int main(int argc, char** argv) try {
    using namespace hyperad::beach;
    using namespace hyperad::detail;
    if (argc != 4) throw std::invalid_argument("Usage: erx_layout d20.bin output_dir beach_hsi_bil.npy");
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    hyperad::benchmarks::Trial trial{3, argv};
    if (trial.lines != lines || trial.config.pixels != pixels || trial.config.bands != bands)
        throw std::invalid_argument("Expected full Beach D20 scan");
    trial.run<FixedEigenErx<20, ParallelProjection<AotD20>>>("direct");
    trial.run<FixedEigenErx<20, ParallelProjection<AotPixelD20>>>("pixel");
    const auto data = read<float>(argv[3], bil);
    trial.scan.assign(data.begin(), data.end());
    trial.run<FixedEigenErx<20, BilProjection>>("bil");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
