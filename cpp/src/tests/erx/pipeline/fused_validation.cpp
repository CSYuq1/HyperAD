// 独立对照融合 SIMD Local 4+1，覆盖分块边界、尾像素、跨批预热和异常退出。
#include "hyperad/erx/pipeline/fused_pipeline.hpp"
#include "hyperad/erx/pipeline/local41.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <omp.h>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace hyperad::detail;

// 同一输入分别整批交给原实现、分批交给十组线程配置，保留未出分行哨兵。
void compare(std::size_t n, std::size_t buffer, bool normalize) {
    const hyperad::ErxConfig config{.bands=108, .pixels=n, .buffer_len=buffer,
                                   .projection_dims=20, .normalise_md=normalize};
    const auto lines = buffer+17;
    std::mt19937 engine{23};
    std::uniform_real_distribution<double> sample{-1., 1.};
    std::vector<double> input(lines*n*108), expected(lines*n, -12345.);
    for (auto& x : input) x = sample(engine);
    Local41 baseline{config, AotPixelD20::weights, LocalMode::fused};
    if (baseline.run(input, expected, [](auto, int, LocalEvent) {}) != 18)
        throw std::runtime_error("Baseline warmup mismatch");
    for (auto team : fused_teams) {
        FusedPipeline detector{config, AotPixelD20::weights, team};
        std::vector<double> scores(lines*n, -12345.);
        std::size_t first = 0;
        for (std::size_t count : std::array<std::size_t, 5>{0, buffer/2, buffer-buffer/2, 2, 15}) {
            const auto ready = detector.run(std::span{input}.subspan(first*n*108, count*n*108),
                                            std::span{scores}.subspan(first*n, count*n),
                                            [](auto, int, FusedEvent) {});
            const auto warm = first < buffer-1 ? std::min(count, buffer-1-first) : 0;
            if (ready != count-warm)
                throw std::runtime_error("Local warmup mismatch");
            first += count;
        }
        for (std::size_t i = 0; i < scores.size(); ++i)
            if (!(std::abs(scores[i]-expected[i]) <= 1e-9*(1+std::abs(expected[i]))))
                throw std::runtime_error("Local score mismatch at width " + std::to_string(n));
    }
}

// 在流水线填满后中断任一线程，不能让其他线程永久等待。
void check_stop() {
    for (int victim = 0; victim < 8; ++victim) {
        FusedPipeline pipe{{.bands=108, .pixels=37, .buffer_len=1, .projection_dims=20},
                     AotPixelD20::weights, {6,2}};
        std::vector<double> input(12*37*108), output(12*37);
        struct Failure {};
        try {
            pipe.run(input, output, [&](auto i, int id, FusedEvent event) {
                if (i == 3 && id == victim && event == FusedEvent::prepared) throw Failure{};
            });
        } catch (const Failure&) {
            continue;
        }
        throw std::runtime_error("Missing worker exception");
    }
}
} // namespace

// 覆盖所有模 8 余数和 Beach 的正式预热长度。
int main() try {
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    for (std::size_t n = 32; n < 40; ++n) compare(n, 1, false);
    compare(7, 3, true);
    compare(452, 99, true);
    check_stop();
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
