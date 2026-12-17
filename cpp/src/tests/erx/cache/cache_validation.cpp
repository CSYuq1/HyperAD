// 展开重复行后交给原融合版，校验缓存回放、同核和跨核评分的逐像素结果。
#include "hyperad/erx/cache/cache_pipeline.hpp"
#include "hyperad/erx/pipeline/fused_pipeline.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace hyperad::detail;

// 同时覆盖未出分哨兵、非整除分块、跨窗口回绕和不回绕的输入。
void compare(std::size_t pixels, std::size_t window) {
    const hyperad::ErxConfig config{
        .bands = 108, .pixels = pixels, .buffer_len = 5, .projection_dims = 20, .normalise_md = true};
    constexpr std::size_t lines = 19;
    const auto stride = pixels * 108;
    std::mt19937 rng{23};
    std::uniform_real_distribution<double> sample{-1., 1.};
    std::vector<double> input(lines * stride), expanded(input.size()), expected(lines * pixels, -12345.);
    for (auto &v : input)
        v = sample(rng);
    for (std::size_t i = 0; i < lines; ++i)
        std::copy_n(input.data() + (i % window) * stride, stride, expanded.data() + i * stride);
    FusedPipeline reference{config, AotPixelD20::weights, {6, 2}};
    const auto count = reference.run(expanded, expected, [](auto, int, FusedEvent) {});
    if (count != lines - config.buffer_len + 1)
        throw std::runtime_error("Reference warmup");
    for (auto team : hot_teams) {
        for (int shift = -1; shift <= (team.producers == 8 && team.scorers == 8 ? 1 : -1); ++shift) {
            HotPipeline pipe{config, AotPixelD20::weights, team};
            std::vector<double> actual(expected.size(), -12345.);
            const auto noop = [](auto, int, HotEvent) {};
            auto ready =
                shift < 0 ? pipe.run(input, actual, noop, window) : pipe.owned(input, actual, noop, window, shift);
            if (ready != count)
                throw std::runtime_error("Incorrect warmup");
            for (std::size_t i = 0; i < actual.size(); ++i)
                if (!(std::abs(actual[i] - expected[i]) <= 1e-9 * (1 + std::abs(expected[i]))))
                    throw std::runtime_error("Cache replay mismatch");
        }
    }
}
} // namespace
// 不需要外部数据、脚本或测速程序。
int main() {
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    compare(37, 1);
    compare(452, 8);
    compare(65, 19);
    std::cout << "Cache parity passed\n";
}
