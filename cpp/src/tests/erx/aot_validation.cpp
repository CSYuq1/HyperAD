// 校验冻结权重、投影的所有列、预热边界和逐像素 ERX 分数。
#include "aot_d20.hpp"
#include "hyperad/erx/eigen_erx_detector.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Projection = hyperad::detail::AotD20;
using Aot = hyperad::detail::FixedEigenErx<20, Projection>;

// 输入单位矩阵，逐元素检查生成的固定偏移、符号和输出布局。
void check_projection() {
    std::vector<double> input(108 * 108);
    for (int i = 0; i < 108; ++i) input[i * 108 + i] = 1;
    std::array<double, 20 * 108> output{};
    Projection::apply(input.data(), output.data(), 108);
    for (int i = 0; i < 108; ++i)
        for (int j = 0; j < 20; ++j)
            if (output[i * 20 + j] != Projection::weights[j * 108 + i])
                throw std::runtime_error("AOT basis projection mismatch");
}

// 无效输入必须在第一次投影之前报错。
void check_rejection() {
    auto weights = Projection::weights;
    weights[0] += 1;
    try {
        Aot invalid{{.bands = 108, .pixels = 2, .projection_dims = 20}, weights};
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Accepted wrong projection");
}

// 测试非整块宽度、连续多行和两种归一化设置，参考路径使用原始 Eigen 稀疏乘法。
template<class Kernel>
void check_stream(std::size_t pixels, bool normalise) {
    hyperad::ErxConfig config{.bands = 108, .pixels = pixels, .buffer_len = 3,
                             .projection_dims = 20, .normalise_md = normalise};
    hyperad::detail::FixedEigenErx<20> eigen{config, Projection::weights};
    hyperad::detail::FixedEigenErx<20, Kernel> aot{config, Projection::weights};
    std::mt19937 engine{42};
    std::uniform_real_distribution<double> sample{-1, 1};
    std::vector<double> input(108 * pixels), reference(pixels, -1), scores(pixels, -1);
    for (int line = 0; line < 10; ++line) {
        for (double& x : input) x = sample(engine);
        if (eigen.process_line(input, reference) != (line >= 2) ||
            aot.process_line(input, scores) != (line >= 2))
            throw std::runtime_error("Incorrect warm-up length");
        for (std::size_t i = 0; i < pixels; ++i) {
            if (!std::isfinite(scores[i]) || !std::isfinite(reference[i]) ||
                std::abs(reference[i] - scores[i]) > 1e-9 * (1 + std::abs(reference[i])) ||
                (line < 2 && scores[i] != -1))
                throw std::runtime_error("AOT score mismatch");
        }
    }
}
} // namespace

// 仅使用本地合成数据，无需下载 Beach 数据集。
int main() {
    try {
        check_projection();
        check_rejection();
        check_stream<Projection>(37, false);
        check_stream<Projection>(452, true);
        check_stream<hyperad::detail::AotPixelD20>(37, false);
        check_stream<hyperad::detail::AotPixelD20>(452, true);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
