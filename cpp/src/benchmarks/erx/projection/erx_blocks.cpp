// 单线程比较逐像素、直接跨像素和两种打包宽度。
#include "hyperad/benchmarks/erx/trial.hpp"
#include "hyperad/erx/projection/aot_block.hpp"
#include "hyperad/erx/eigen_erx_detector.hpp"
#include <iostream>

// 所有变体共享同一份原始双精度回放。
int main(int argc, char** argv) try {
    using namespace hyperad::detail;
    const hyperad::benchmarks::Trial trial{argc, argv};
    trial.run<FixedEigenErx<20, AotPixelD20>>("pixel");
    trial.run<FixedEigenErx<20, AotD20>>("direct");
    trial.run<FixedEigenErx<20, AotBlock<4>>>("block4");
    trial.run<FixedEigenErx<20, AotBlock<8>>>("block8");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
