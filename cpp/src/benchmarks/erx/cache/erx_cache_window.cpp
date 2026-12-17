// 测量不同输入窗口及相同数据分散到不同地址的吞吐差异。
#include "hyperad/benchmarks/erx/trial.hpp"
#include "hyperad/erx/cache/cache_pipeline.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include <numeric>

using namespace hyperad::detail;
using namespace hyperad::benchmarks;
using Clock = std::chrono::steady_clock;
using E = HotEvent;
namespace {
struct alignas(64) Stamp {
    Clock::time_point a, b;
};
} // namespace

// 预热、吞吐和阶段回放分开计时，实时打印每轮吞吐。
int main(int argc, char **argv) try {
    if (argc != 3 && argc != 4)
        throw std::invalid_argument("Usage: erx_cache_window d20.bin output [window]");
    Trial t{3, argv};
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    const auto n = t.lines, m = t.stride;
    if (n != 3072 || t.warmup > 512)
        throw std::invalid_argument("Expected Beach scan with 3072 lines");
    const std::vector<double> original = t.scan;
    std::vector<double> y(n * t.config.pixels), ref(y.size());
    std::vector<Stamp> stamps(n * 3);
    std::ofstream f(t.directory / "rates.csv"), g(t.directory / "stages.csv");
    f.exceptions(std::ios::failbit | std::ios::badbit);
    g.exceptions(std::ios::failbit | std::ios::badbit);
    f << "round,window,lines_s,checksum\n";
    g << "window,line,production_ns,score_ns\n";
    const auto noop = [](auto, int, E) {};
    std::vector<int> cases = {3072, 1, 2, 4, 8, 12, 16, 32, 64, 128, 256, 512, -8};
    // 指定单窗口时沿用原 profile.cpp 的 16 轮无探针路径。
    const char *selected = argc == 4 ? argv[3] : std::getenv("WINDOW");
    if (selected) {
        const int window = std::stoi(selected);
        if (window != -8 && (window < 1 || window > 3072))
            throw std::invalid_argument("Window must be 1..3072 or -8");
        cases = {window};
    }
    for (int r = 0; r < (selected ? 16 : 9); r++) {
        for (int j = 0; j < int(cases.size()); j++) {
            int k = cases[(r * 5 + j) % cases.size()];
            auto w = k < 0 ? n : std::size_t(k);
            if (k < 0) {
                for (size_t i = 8; i < n; i++)
                    std::copy_n(original.data() + (i % 8) * m, m, t.scan.data() + i * m);
            }
            HotPipeline p{t.config, t.weights, {6, 2}};
            // 先完成 512 行，窗口输入从第一行反复使用。
            size_t warm = 512;
            auto input = std::span(t.scan);
            auto output = std::span(y);
            const auto a =
                p.run(input.first(warm * m), output.first(warm * t.config.pixels), noop, std::min(w, warm));
            if (a != warm - t.warmup)
                return 2;
            if (selected || r < 8) {
                auto start = Clock::now();
                auto count = p.run(input, output, noop, w);
                double sec = std::chrono::duration<double>(Clock::now() - start).count();
                if (count != n)
                    return 3;
                double sum = std::accumulate(y.begin(), y.end(), 0.);
                if (!std::isfinite(sum))
                    return 4;
                f << r << ',' << k << ',' << std::setprecision(12) << n / sec << ',' << sum << std::endl;
                std::cout << k << ",20," << r + 1 << ',' << sec * 1e6 / n << ',' << n / sec << std::endl;
                if (!selected && k == 8)
                    ref = y;
                if (!selected && k == -8 && r == 0 && ref != y)
                    return 5;
            } else {
                p.run(
                    input, output,
                    [&](size_t i, int id, E e) {
                        if (id != 0 && id != 2)
                            return;
                        auto &s = stamps[id * n + i];
                        if (e == E::active)
                            s.a = Clock::now();
                        if (e == E::finish)
                            s.b = Clock::now();
                    },
                    w);
                for (size_t i = 0; i < n; i++) {
                    auto ns = [&](int id) {
                        auto &s = stamps[id * n + i];
                        return std::chrono::duration_cast<std::chrono::nanoseconds>(s.b - s.a).count();
                    };
                    g << k << ',' << i << ',' << ns(2) << ',' << ns(0) << '\n';
                }
            }
            if (k < 0)
                std::copy(original.begin(), original.end(), t.scan.begin());
        }
        std::cerr << r << " done\n";
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
