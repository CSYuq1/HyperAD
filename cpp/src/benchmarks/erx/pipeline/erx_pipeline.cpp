// 对比逐像素 AOT 单线程、行内 OpenMP 和跨行双缓冲。吞吐与延迟分两次回放。
#include "hyperad/benchmarks/erx/trial.hpp"
#include "hyperad/erx/eigen_erx_detector.hpp"
#include "hyperad/erx/projection/parallel_projection.hpp"
#include "hyperad/erx/pipeline/pixel_pipeline.hpp"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace hyperad::detail;
using hyperad::benchmarks::Trial;
using Clock = std::chrono::steady_clock;
using Single = FixedEigenErx<20, AotPixelD20>;
using Split = ParallelProjection<AotPixelD20>;

struct alignas(64) Stamp {
    Clock::time_point submit, start, finish;
};

// 预热与正式区间分别排空，计时覆盖第一行提交到最后一行出分，包含填充与排空。
template<bool Trace, class Detector>
double replay(const Trial& trial, std::span<double> scores, std::span<Stamp> stamps) {
    Detector detector{trial.config, trial.weights};
    const auto batch = [&](std::size_t first, std::size_t count, bool scoring) {
        if constexpr (std::is_same_v<Detector, PixelPipeline>) {
            detector.run(std::span{trial.scan}.subspan(first * trial.stride, count * trial.stride),
                         scores.subspan(first * trial.config.pixels, count * trial.config.pixels),
                         [&](std::size_t i) {
                             if constexpr (Trace) stamps[first+i].submit = Clock::now();
                         },
                         [&](std::size_t i) {
                             if constexpr (Trace) stamps[first+i].start = Clock::now();
                         },
                         [&](std::size_t i, bool ready) {
                             if constexpr (Trace) stamps[first+i].finish = Clock::now();
                             if (ready != scoring) throw std::runtime_error("Pipeline warmup mismatch");
                         });
        } else {
            for (auto i = first; i < first + count; ++i) {
                if constexpr (Trace) stamps[i].start = stamps[i].submit = Clock::now();
                const bool ready = detector.process_line(trial.row(i),
                    scores.subspan(i * trial.config.pixels, trial.config.pixels));
                if constexpr (Trace) stamps[i].finish = Clock::now();
                if (ready != scoring) throw std::runtime_error("AOT warmup mismatch");
            }
        }
    };
    batch(0, trial.warmup, false);
    const auto begin = Clock::now();
    batch(trial.warmup, trial.lines - trial.warmup, true);
    return std::chrono::duration<double, std::micro>(Clock::now() - begin).count() / (trial.lines - trial.warmup);
}

// 采用最近秩百分位，输入是已排序的纳秒值。
long long percentile(const std::vector<long long>& sorted, std::size_t pct) {
    return sorted[(sorted.size() * pct + 99) / 100 - 1];
}

// 每轮重置检测器，保留原始逐行时间和最后一次回放的分数。
template<class Detector>
void measure(const Trial& trial, const std::string& name, int threads) {
    omp_set_num_threads(threads);
    std::vector<Stamp> stamps(trial.lines);
    std::vector<double> scores(trial.lines * trial.config.pixels, -12345.);
    std::ofstream raw{trial.directory / (name + ".csv")};
    raw.exceptions(std::ios::badbit | std::ios::failbit);
    raw << "round,line,submit_ns,start_ns,finish_ns\n";
    std::vector<long long> latency;
    for (int round = 1; round <= 5; ++round) {
        const double us = replay<false, Detector>(trial, scores, {});
        std::cout << name << ",20," << round << ',' << std::setprecision(9) << us << ',' << 1e6/us << std::endl;
        replay<true, Detector>(trial, scores, stamps);
        if constexpr (std::is_same_v<Detector, FixedEigenErx<20, Split>>)
            if (Split::workers != threads) throw std::runtime_error("Unexpected OpenMP team size");
        const auto origin = stamps[trial.warmup].submit;
        const auto ns = [&](Clock::time_point point) {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(point - origin).count();
        };
        for (auto i = trial.warmup; i < trial.lines; ++i) {
            const auto& t = stamps[i];
            raw << round << ',' << i+1 << ',' << ns(t.submit) << ',' << ns(t.start) << ',' << ns(t.finish) << '\n';
            latency.push_back(ns(t.finish) - ns(t.submit));
        }
    }
    raw.close();
    std::sort(latency.begin(), latency.end());
    std::cerr << name << " submit-to-score (us) P50=" << percentile(latency, 50)/1000.
              << " P95=" << percentile(latency, 95)/1000. << " P99=" << percentile(latency, 99)/1000. << '\n';
    std::ofstream file{trial.directory / (name + ".bin"), std::ios::binary};
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(scores.data()), scores.size() * sizeof(double));
    file.close();
}
} // namespace

// CLion 默认运行全部对照。可按模式独立启动，避免其它 OpenMP 团队残留。
int main(int argc, char** argv) try {
    if (argc != 3 && argc != 4)
        throw std::invalid_argument("Usage: erx_pipeline d20.bin output_dir [single|pipeline|omp2|omp4|omp8]");
    const std::string_view mode = argc == 4 ? argv[3] : "all";
    const Trial trial{3, argv};
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    bool ran = false;
    if (mode == "all" || mode == "single") {
        measure<Single>(trial, "single", 1);
        ran = true;
    }
    if (mode == "all" || mode == "pipeline") {
        measure<PixelPipeline>(trial, "pipeline", 2);
        ran = true;
    }
    for (int n : {2, 4, 8}) {
        const auto name = "omp" + std::to_string(n);
        if (mode == "all" || mode == name) {
            measure<FixedEigenErx<20, Split>>(trial, name, n);
            ran = true;
        }
    }
    if (!ran) throw std::invalid_argument("Unknown pipeline comparison mode");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
