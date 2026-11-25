#include "hyperad/benchmarks/rx/rx_early_exit_benchmark.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <string_view>

namespace hyperad::rx_benchmark {
namespace {

using Clock = std::chrono::steady_clock;
using ScoreMethod = void (rx::Scorer::*)(rx::Line, rx::CholeskyFactor, float, rx::Decisions);

struct Method {
    std::string_view name;  // 统计输出中标识这条评分路径的名称。
    ScoreMethod score;  // 指向 Scorer 成员函数，决定计时调用哪条评分路径。
};

constexpr std::array methods{  // 待比较的路径名称和成员函数，数组下标也是统计槽位。
    Method{"scalar_full", &rx::Scorer::score_line_scalar},
    Method{"checkpoint8", &rx::Scorer::score_line_checkpoint8},
    Method{"simd_full", &rx::Scorer::score_line_simd},
};
constexpr std::size_t warmup_lines = 8;  // 每种评分方法在正式计时前先处理的行数。

// 原地排序非空的延迟样本，打印 P50、P95、P99、吞吐和累计告警数。
void print_summary(std::string_view name, std::vector<double>& samples,
                   std::size_t alarms, std::size_t pixels_per_line) {
    std::ranges::sort(samples);
    // name 给出方法名，samples 是逐行微秒样本；alarms 与 pixels_per_line 用于汇总告警和吞吐。
    const auto quantile = [&samples](double fraction) {  // 从排序后的微秒样本取最近秩分位数，fraction 取值为 (0, 1]。
        return samples[static_cast<std::size_t>(std::ceil(samples.size() * fraction)) - 1];
    };
    const double rate = 1e6 * samples.size() / std::accumulate(samples.begin(), samples.end(), 0.0);  // 所有计时行数除以累计秒数，单位为行/秒。
    std::cout << name << " line_us_p50=" << quantile(.50)
              << " p95=" << quantile(.95) << " p99=" << quantile(.99)
              << " lines/s=" << rate << " spectra/s=" << rate * pixels_per_line
              << " alarms=" << alarms << '\n';
}

}

// 对至少有 warmup_lines 条线的扫描重复逐行评分，分别汇总每条路径的计时样本。
void benchmark(const Scan& scan, ScanShape shape, rx::Scorer& scorer, rx::CholeskyFactor factor) {
    std::array<std::vector<double>, methods.size()> times{};  // 按方法分组保存的单行延迟，单位为微秒。
    std::array<std::size_t, methods.size()> alarm_counts{};  // 每种方法在正式计时阶段的累计告警数。
    std::vector<std::uint8_t> out(shape.pixels_per_line);  // 当前扫描线的逐像素 0/1 判定，由各评分方法轮流覆盖。
    // mode 是方法下标；line 引用 scan 中的一条线。先处理同一批预热行。
    for (std::size_t mode = 0; mode < methods.size(); ++mode) {
        times[mode].reserve(repeats * scan.size());
        for (const auto& line : std::span(scan).first(warmup_lines)) {
            (scorer.*methods[mode].score)(line, factor, threshold, out);
        }
    }

    // repeat 为计时轮次，order 是本轮执行顺序；两者共同决定实际方法下标。
    for (std::size_t repeat = 0; repeat < repeats; ++repeat) {
        for (std::size_t order = 0; order < methods.size(); ++order) {
            const auto mode = (repeat + order) % methods.size();  // 本次调用的方法下标，按重复轮次轮换以减小顺序偏差。
            for (const auto& line : scan) {
                // 只测评分调用。数据生成、计数和输出均在计时区间外。
                const auto start = Clock::now();  // 开始处理本行时的单调时钟时间点。
                (scorer.*methods[mode].score)(line, factor, threshold, out);
                const auto end = Clock::now();  // 本行计算完成时的单调时钟时间点。
                const std::chrono::duration<double, std::micro> elapsed = end - start;  // 一次评分调用的持续时间，以浮点微秒表示。
                times[mode].push_back(elapsed.count());
                alarm_counts[mode] += std::ranges::count(out, true);
            }
        }
    }

    for (std::size_t mode = 0; mode < methods.size(); ++mode) {
        print_summary(methods[mode].name, times[mode], alarm_counts[mode], shape.pixels_per_line);
    }
}

}
