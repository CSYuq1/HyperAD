// 原逐像素 AOT 作参考，检查所有线程配置的分区、跨批背景、预热与出错退出。
#include "hyperad/erx/eigen_erx_detector.hpp"
#include "hyperad/erx/pipeline/hybrid_pipeline.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <omp.h>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using namespace hyperad::detail;

// 非整除行宽、奇偶批次以及不同预热边界均与单线程逐像素比对。
void compare(std::size_t n, std::size_t buffer, bool normalize) {
    hyperad::ErxConfig config{.bands=108, .pixels=n, .buffer_len=buffer,
                              .projection_dims=20, .normalise_md=normalize};
    constexpr std::size_t lines = 137;
    std::mt19937 engine{23};
    std::uniform_real_distribution<double> sample{-1., 1.};
    std::vector<double> input(lines*n*108), expected(lines*n, -12345.);
    for (auto& x : input) x = sample(engine);
    FixedEigenErx<20, AotPixelD20> serial{config, AotPixelD20::weights};
    for (std::size_t i = 0; i < lines; ++i)
        if (serial.process_line(std::span{input}.subspan(i*n*108, n*108),
                                std::span{expected}.subspan(i*n, n)) != (i+1 >= buffer))
            throw std::runtime_error("Reference warmup mismatch");
    for (auto team : hybrid_teams) {
        for (bool local : {false, true}) {
            HybridPipeline pipe{config, AotPixelD20::weights, team, local};
            std::vector<double> scores(lines*n, -12345.);
            std::array<int, 8> calls{};
            std::size_t first = 0;
            for (std::size_t count : {0, 1, 2, 95, 3, 36}) {
                auto ready = pipe.run(std::span{input}.subspan(first*n*108, count*n*108),
                                      std::span{scores}.subspan(first*n, count*n),
                                      [&](auto, int id, HybridEvent e) {
                                          if (e == HybridEvent::done) ++calls[id];
                                      });
                const auto warm = buffer > first+1 ? std::min(count, buffer-first-1) : 0;
                if (ready != count - warm) throw std::runtime_error("Hybrid warmup mismatch");
                first += count;
            }
            for (int i = 0; i < team.producers + team.scorers; ++i)
                if (calls[i] != int(i < team.scorers ? lines + 1 - buffer : lines))
                    throw std::runtime_error("Incorrect worker participation");
            for (std::size_t i = 0; i < expected.size(); ++i) {
                if (!(std::abs(expected[i] - scores[i]) <= 1e-9 * (1 + std::abs(expected[i]))))
                    throw std::runtime_error("Hybrid score mismatch");
            }
        }
    }
}

// 任意组长或助手异常时，其余线程必须退出等待。
void check_stop() {
    for (int victim = 0; victim < 4; ++victim) {
        HybridPipeline pipe{{.bands=108, .pixels=7, .buffer_len=1, .projection_dims=20},
                            AotPixelD20::weights, {2,2}, true};
        std::vector<double> input(30*7*108), output(30*7);
        struct Failure {};
        try {
            pipe.run(input, output, [&](auto i, int id, HybridEvent e) {
                if (i == 3 && id == victim && e == HybridEvent::active) throw Failure{};
            });
        } catch (const Failure&) {
            continue;
        }
        throw std::runtime_error("Missing worker exception");
    }
}
} // namespace

// 使用合成数据，不依赖外部文件或测速程序。
int main() try {
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    compare(37, 1, false);
    compare(452, 99, true);
    check_stop();
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
