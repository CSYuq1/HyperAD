// 无外部数据测试分块尾部、并行投影和低精度光谱解码。
#include "hyperad/erx/projection/aot_block.hpp"
#include "hyperad/erx/storage/compact_scan.hpp"
#include "hyperad/erx/projection/parallel_projection.hpp"
#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace hyperad::detail;

// 非整块宽度和小于线程数的行也必须覆盖所有像素。
template<class Projection>
void check(const std::vector<double>& input, const std::vector<double>& expected) {
    std::vector<double> result(expected.size(), -12345.);
    Projection::apply(input.data(), result.data(), input.size() / 108);
    for (std::size_t i = 0; i < result.size(); ++i)
        if (!(std::abs(result[i] - expected[i]) < 1e-12))
            throw std::runtime_error("Projection mismatch");
}

// 包括常量波段、负数、范围外饱和以及校准后第一行的偏移。
void check_storage() {
    constexpr std::array input{-1., 7., 1., 7., 0., 8., 5., 6.};
    std::array<double, 4> output{};
    CompactScan<std::uint8_t>{input, 2, 4}.decode(1, output);
    if (!(std::abs(output[0]) <= 1. / 255) || output[1] != 7 || output[2] != 1 || output[3] != 7)
        throw std::runtime_error("UINT8 calibration mismatch");
    CompactScan<Eigen::half>{input, 2, 4}.decode(1, output);
    if (output != std::array{0., 8., 5., 6.}) throw std::runtime_error("FP16 mismatch");
    CompactScan<float>{input, 2, 4}.decode(0, output);
    if (output != std::array{-1., 7., 1., 7.}) throw std::runtime_error("FP32 mismatch");
}
} // namespace

// 用原始逐像素实现作为双精度投影参考。
int main() try {
    omp_set_num_threads(4);
    Eigen::setNbThreads(1);
    std::mt19937 rng{23};
    std::uniform_real_distribution<double> sample{-1, 1};
    for (int pixels : {2, 4, 8, 37, 452}) {
        std::vector<double> input(pixels * 108), expected(pixels * 20);
        for (auto& x : input) x = sample(rng);
        AotPixelD20::apply(input.data(), expected.data(), pixels);
        check<AotBlock<4>>(input, expected);
        check<AotBlock<8>>(input, expected);
        check<ParallelProjection<SparseD20>>(input, expected);
        check<ParallelProjection<AotPixelD20>>(input, expected);
        check<ParallelProjection<AotD20>>(input, expected);
    }
    check_storage();
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
