// 对照原逐像素 AOT，验证双缓冲跨批排空、预热边界、顺序和异常退出。
#include "hyperad/erx/eigen_erx_detector.hpp"
#include "hyperad/erx/pipeline/pixel_pipeline.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <omp.h>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using namespace hyperad::detail;

// 交换奇偶批长度，跨批保持同一个 EMA 背景。用独立输入检查每行与每个像素。
void compare(std::size_t pixels, std::size_t buffer, bool normalize) {
    hyperad::ErxConfig config{.bands=108, .pixels=pixels, .buffer_len=buffer,
                              .projection_dims=20, .normalise_md=normalize};
    PixelPipeline pipe{config, AotPixelD20::weights};
    FixedEigenErx<20, AotPixelD20> serial{config, AotPixelD20::weights};
    std::mt19937 engine{23};
    std::uniform_real_distribution<double> sample{-1, 1};
    for (std::size_t lines : {0, 1, 3, 2, 97, 127}) {
        std::vector<double> input(lines * pixels * 108);
        std::vector<double> scores(lines * pixels, -12345.), expected = scores;
        std::vector<bool> ready(lines);
        for (auto& x : input) x = sample(engine);
        for (std::size_t i = 0; i < lines; ++i)
            ready[i] = serial.process_line(std::span{input}.subspan(i*pixels*108, pixels*108),
                                           std::span{expected}.subspan(i*pixels, pixels));
        std::size_t next = 0;
        pipe.run(input, scores, [](auto) {}, [](auto) {}, [&](std::size_t i, bool valid) {
            if (i != next++ || ready[i] != valid) throw std::runtime_error("Out of order or bad warmup");
        });
        if (next != lines) throw std::runtime_error("Missing pipeline output");
        for (std::size_t i = 0; i < scores.size(); ++i)
            if (!(std::abs(expected[i] - scores[i]) <= 1e-10 * (1 + std::abs(expected[i]))))
                throw std::runtime_error("Pipeline score mismatch");
    }
}

// 在任一端抛出异常，另一端即使已在等待也必须退出。
void cancel(bool producer) {
    PixelPipeline pipe{{.bands=108, .pixels=4, .buffer_len=1, .projection_dims=20}, AotPixelD20::weights};
    std::vector<double> input(20*4*108), output(20*4);
    try {
        pipe.run(input, output, [](auto) {}, [&](auto i) {
            if (producer && i == 3) throw std::logic_error("producer");
        }, [&](auto i, bool) {
            if (!producer && i == 3) throw std::logic_error("consumer");
        });
    } catch (const std::logic_error&) {
        return;
    }
    throw std::runtime_error("Failed to propagate exception");
}
} // namespace

// CTest 不依赖 Beach 文件或测速程序。
int main() try {
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    compare(37, 1, false);
    compare(452, 99, true);
    cancel(true);
    cancel(false);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
