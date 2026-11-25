#include "hyperad/benchmarks/rx/rx_early_exit_benchmark.hpp"

#include <charconv>
#include <exception>
#include <string_view>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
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
}

// CTest 调用此函数，默认扫描 108 波段、640 像素；可传入两个尺寸缩小测试。
int rx_early_exit_benchmark(int argc, char* argv[]) {
    namespace rx = hyperad::rx;
    namespace benchmark = hyperad::rx_benchmark;

    try {
        benchmark::ScanShape shape{108, 640};  // 本次实验的原始波段数与扫描线宽度。
        // argc 包含测试名；argv[1]、argv[2] 是可选的波段数和行宽。
        if (argc == 3) shape = {dimension(argv[1]), dimension(argv[2])};
        else if (argc != 1) throw std::invalid_argument("Expected [bands pixels]");
        if (shape.pixels_per_line > std::numeric_limits<std::size_t>::max() / shape.bands) {
            throw std::invalid_argument("Scan line dimensions are too large");
        }

        rx::Scorer scorer(shape.bands);  // 四个场景共用的评分器，内部复用白化工作区。
        const auto factor = benchmark::make_factor(shape.bands);  // 各评分方法共享的合成下三角因子，按行存放。
        std::cout << std::fixed << std::setprecision(3)
                  << "seed=" << benchmark::seed << " bands=" << shape.bands
                  << " pixels=" << shape.pixels_per_line << " lines=" << benchmark::line_count
                  << " repeats=" << benchmark::repeats << " threshold=" << benchmark::threshold << '\n';
        // 比较两种异常频率，并观察异常落在首、末白化分量时能否提前越界。
        // prevalence 为每像素异常概率，defect_band 为被注入异常的白化分量下标。
        for (double prevalence : {0.001, 0.5}) {
            for (std::size_t defect_band : {std::size_t(0), shape.bands - 1}) {
                std::cout << "\nprevalence=" << prevalence
                          << " changed_whitened_component=" << defect_band + 1 << '\n';
                const auto scan = benchmark::make_scan(shape, factor, prevalence, defect_band);  // 本场景所有扫描线，行内按像素连续存放各波段。
                benchmark::validate(scan, shape, scorer, factor);
                benchmark::benchmark(scan, shape, scorer, factor);
            }
        }
    } catch (const std::exception& error) {  // 将本次测试失败的原因交给 CTest。
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
