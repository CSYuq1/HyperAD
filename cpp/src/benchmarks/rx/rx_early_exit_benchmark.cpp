// 对合成 RX 扫描线重复测速，汇总各评分路径的延迟与吞吐量。

#include "hyperad/fixtures/rx/synthetic_rx_scan.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace rx = hyperad::rx;
using hyperad::rx_fixture::Scan;
using hyperad::rx_fixture::ScanShape;
using hyperad::rx_fixture::threshold;

constexpr int repeats = 5;  // 同一批扫描线参与正式计时的轮数。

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


// 对至少有 warmup_lines 条线的扫描重复逐行评分，分别汇总每条路径的计时样本。
void measure_latency(const Scan& scan, ScanShape shape, rx::Scorer& scorer, rx::CholeskyFactor factor) {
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

// 解析一个正整数尺寸，拒绝负数、溢出和多余字符。
std::size_t dimension(std::string_view text) {
    std::size_t value = 0;  // 从参数文本解析出的波段数或行宽。
    const auto end = text.data() + text.size();  // 参数文本的尾后指针，用于检查数字之后是否还有字符。
    // ptr 指向首个未解析字符；error 指示格式错误或整数溢出。
    const auto [ptr, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || ptr != end || value == 0)
        throw std::invalid_argument("Expected a positive integer dimension");
    return value;
}
} // namespace

int rx_early_exit_benchmark(int argc, char* argv[]) {
    namespace fixture = hyperad::rx_fixture;

    try {
        fixture::ScanShape shape{108, 640};  // 本次实验的原始波段数与扫描线宽度。
        // argc 包含程序名；argv[1]、argv[2] 是可选的波段数和行宽。
        if (argc == 3) shape = {dimension(argv[1]), dimension(argv[2])};
        else if (argc != 1) throw std::invalid_argument("Expected [bands pixels]");
        if (shape.pixels_per_line > std::numeric_limits<std::size_t>::max() / shape.bands) {
            throw std::invalid_argument("Scan line dimensions are too large");
        }

        rx::Scorer scorer(shape.bands);  // 四个场景共用的评分器，内部复用白化工作区。
        const auto factor = fixture::make_factor(shape.bands);  // 各评分方法共享的合成下三角因子，按行存放。
        std::cout << std::fixed << std::setprecision(3)
                  << "seed=" << fixture::seed << " bands=" << shape.bands
                  << " pixels=" << shape.pixels_per_line << " lines=" << fixture::line_count
                  << " repeats=" << repeats << " threshold=" << fixture::threshold << '\n';
        // 比较两种异常频率，并观察异常落在首、末白化分量时能否提前越界。
        // prevalence 为每像素异常概率，defect_band 为被注入异常的白化分量下标。
        for (double prevalence : {0.001, 0.5}) {
            for (std::size_t defect_band : {std::size_t(0), shape.bands - 1}) {
                std::cout << "\nprevalence=" << prevalence
                          << " changed_whitened_component=" << defect_band + 1 << '\n';
                const auto scan = fixture::make_scan(shape, factor, prevalence, defect_band);  // 本场景所有扫描线，行内按像素连续存放各波段。
                measure_latency(scan, shape, scorer, factor);
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
