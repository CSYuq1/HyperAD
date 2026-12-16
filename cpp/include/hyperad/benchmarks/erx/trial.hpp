// 三组独立实验共用原始 scan.bin 布局、预热边界与计时口径。
#pragma once

#include "hyperad/erx/erx_config.hpp"
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace hyperad::benchmarks {
struct Trial {
    ErxConfig config;
    std::size_t lines{}, stride{}, warmup{};
    std::vector<double> weights, scan;
    std::filesystem::path directory;

    // 只读 erx_convert_scan 的投影回放文件，按真实长度校验头部再分配。
    Trial(int argc, char** argv) {
        if (argc != 3) throw std::invalid_argument("Usage: target scan.bin output_directory");
        std::ifstream file{argv[1], std::ios::binary};
        file.exceptions(std::ios::failbit | std::ios::badbit);
        std::size_t dims;
        file >> lines >> config.pixels >> config.bands >> dims >> config.buffer_len
             >> config.momentum >> config.normalise_md;
        if (file.get() != '\n' || config.pixels < 2 || !config.bands || !dims ||
            !config.buffer_len || lines < config.buffer_len || !(config.momentum >= 0 && config.momentum <= 1))
            throw std::invalid_argument("Invalid scan header");
        const auto bytes = std::filesystem::file_size(argv[1]) - file.tellg();
        const auto values = bytes / sizeof(double);
        if (bytes % sizeof(double) || dims > values / config.bands ||
            lines > (values - dims * config.bands) / config.bands / config.pixels)
            throw std::invalid_argument("Truncated scan");
        config.projection_dims = dims;
        stride = config.bands * config.pixels;
        warmup = config.buffer_len - 1;
        weights.resize(dims * config.bands);
        scan.resize(lines * stride);
        file.read(reinterpret_cast<char*>(weights.data()), weights.size() * sizeof(double));
        file.read(reinterpret_cast<char*>(scan.data()), scan.size() * sizeof(double));
        directory = argv[2];
        std::filesystem::create_directories(directory);
        std::cout << "variant,dims,round,us_per_line,lines_per_s\n";
    }

    // 普通路径直接借用双精度行，压缩路径另传解码函数。
    std::span<const double> row(std::size_t i) const {
        return std::span{scan}.subspan(i * stride, stride);
    }

    // 每轮重建背景，计时只覆盖有效评分行，保存最后一轮的完整分数。
    template<class Detector, class Input>
    void run(const std::string& name, Input input) const {
        using Clock = std::chrono::steady_clock;
        std::vector<double> scores(lines * config.pixels, -12345.);
        for (int round = 1; round <= 5; ++round) {
            Detector detector{config, weights};
            auto process = [&](std::size_t i) {
                return detector.process_line(input(i), std::span{scores}.subspan(i * config.pixels, config.pixels));
            };
            for (std::size_t i = 0; i < warmup; ++i)
                if (process(i)) throw std::runtime_error("Early score");
            const auto start = Clock::now();
            for (auto i = warmup; i < lines; ++i)
                if (!process(i)) throw std::runtime_error("Missing score");
            const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / (lines - warmup);
            std::cout << name << ',' << config.projection_dims.value_or(config.bands) << ',' << round << ','
                      << std::setprecision(9) << us << ',' << 1e6 / us << std::endl;
        }
        std::ofstream out{directory / (name + ".bin"), std::ios::binary};
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.write(reinterpret_cast<const char*>(scores.data()), scores.size() * sizeof(double));
        out.close();
    }

    // 无输入转换的基线和投影实验。
    template<class Detector>
    void run(const std::string& name) const {
        run<Detector>(name, [&](std::size_t i) { return row(i); });
    }
};
} // namespace hyperad::benchmarks
