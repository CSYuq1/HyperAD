// 逐维回放 FP8 Beach，计时排除输入重排、查表构建、预热和分数写盘。
#include "hyperad/erx/storage/fp8_erx.hpp"
#include "hyperad/io/beach.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <string>
#include <vector>

// 输出仅含有效行，每个分数为一个 E4M3FN 字节。
int main(int argc, char** argv) try {
    using namespace hyperad::beach;
    using namespace hyperad::fp8;
    if (argc != 3) throw std::invalid_argument("Usage: erx_fp8 beach_hsi_fp8_e4m3fn.npy output_dir");
    const std::filesystem::path dir{argv[2]};
    std::filesystem::create_directories(dir);
    const auto raw = read<Byte>(argv[1], original);
    if (std::ranges::any_of(raw, [](Byte v) { return (v & 127) == 127; }))
        throw std::invalid_argument("FP8 NaN input");
    std::vector<Byte> scan(raw.size());
    for (std::size_t p = 0; p < pixels; ++p)
        for (std::size_t l = 0; l < lines; ++l)
            std::copy_n(raw.data() + (p * lines + l) * bands, bands, scan.data() + l * stride + p * bands);
    static const Tables tables;
    constexpr std::size_t warm = 98;
    std::vector<Byte> scores(lines * pixels);
    std::cout << "dims,us_per_line,lines_per_s,regularized_lines,retries,max_loading,zero_sigma_lines\n";
    for (int d : {5, 10, 20, 30, 40, 50, 60, 70, 80, 0}) {
        Detector detector{tables, d};
        const auto process = [&](std::size_t i) {
            return detector.process(std::span{scan}.subspan(i * stride, stride),
                                    std::span{scores}.subspan(i * pixels, pixels));
        };
        for (std::size_t i = 0; i < warm; ++i)
            if (process(i)) throw std::runtime_error("Early output");
        using Clock = std::chrono::steady_clock;
        const auto begin = Clock::now();
        for (auto i = warm; i < lines; ++i)
            if (!process(i)) throw std::runtime_error("Missing score");
        const double us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count() / (lines - warm);
        const auto label = d ? std::to_string(d) : "full";
        std::ofstream file{dir / ("fp8_" + label + ".bin"), std::ios::binary};
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.write(reinterpret_cast<const char*>(scores.data() + warm * pixels), (lines - warm) * pixels);
        file.close();
        std::cout << label << ',' << std::setprecision(9) << us << ',' << 1e6 / us << ','
                  << detector.regularized << ',' << detector.retries << ',' << decode(detector.max_loading)
                  << ',' << detector.constant_scores << std::endl;
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
