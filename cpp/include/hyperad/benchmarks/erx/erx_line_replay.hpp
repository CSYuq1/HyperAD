// 定义 ERX 性能回放使用的缓冲区和逐行计时逻辑。

#pragma once

#include "hyperad/erx/erx_config.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace hyperad::benchmark {

// 缓冲区归调用方所有；每行一个状态和耗时，每个像素一个输出分数。
struct ReplayBuffers {
    std::span<const double> scan;  // 借用的只读输入，按扫描线、像素、原始波段依次展开。
    std::span<double> scores;  // 借用的输出，按扫描线、像素排列；预热行保留调用方的原值。
    std::span<std::uint8_t> ready;  // 每行一个状态字节，1 表示该行已写出分数。
    std::span<double> elapsed_us;  // 每行一次 process_line 调用的耗时，单位为微秒。
};

// 为本次回放创建检测器，只计量每行 process_line 的耗时。
// config 决定每行形状，weights 与 Python 共用，buffers 的各数组按同一个行号 i 切片。
template<class Detector>
void replay(ErxConfig config, std::span<const double> weights, ReplayBuffers buffers) {
    Detector detector{config, weights};  // 整个回放共用的检测器，使背景统计延续到下一行。
    const auto line_size = config.pixels * config.bands;  // 一条扫描线占用的输入标量数，单位为 double 元素。
    // 检查各视图描述同样多的扫描线，避免不一致的长度导致 subspan 越界。
    const auto lines = buffers.ready.size();  // 状态数组的长度给出本次回放的扫描线数。
    if (buffers.elapsed_us.size() != lines ||
        buffers.scan.size() % line_size != 0 || buffers.scan.size() / line_size != lines ||
        buffers.scores.size() % config.pixels != 0 || buffers.scores.size() / config.pixels != lines) {
        throw std::invalid_argument("Inconsistent ERX replay buffer lengths");
    }
    using Clock = std::chrono::steady_clock;
    for (std::size_t i = 0; i < lines; ++i) {
        const auto input = buffers.scan.subspan(i * line_size, line_size);  // 当前扫描线的只读光谱视图。
        const auto output = buffers.scores.subspan(i * config.pixels, config.pixels);  // 本行可写的分数区间。
        const auto start = Clock::now();  // 开始处理本行时的单调时钟时间点。
        const bool ready = detector.process_line(input, output);  // 本次调用是否已经越过预热边界并写出分数。
        const auto end = Clock::now();  // 本行计算完成时的单调时钟时间点。
        buffers.ready[i] = ready;
        buffers.elapsed_us[i] = std::chrono::duration<double, std::micro>{end - start}.count();
    }
}

// 按有效维数从 1..200 中选择固定维数基准并回放。
void replay_fixed(ErxConfig config, std::span<const double> weights, ReplayBuffers buffers);

}  // namespace hyperad::benchmark
