// 比较八核本地评分、相邻块轮换及跨行流水线，记录各线程事件。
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
#include <sched.h>

using namespace hyperad::detail;
using namespace hyperad::benchmarks;
using Clock = std::chrono::steady_clock;
using E = HotEvent;
namespace {
struct alignas(64) Stamp {
    long long t[int(E::count)]{};
};
} // namespace

// 预热、吞吐和阶段回放分开计时，实时打印每轮吞吐。
int main(int argc, char **argv) try {
    if (argc < 3 || argc > 5)
        throw std::invalid_argument("Usage: erx_owner d20.bin output [owner|rotate|6+2|5+3|4+4] [hot|full]");
    Trial t{3, argv};
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    const std::string mode = argc >= 4 ? argv[3] : "owner";
    const std::string dataset = argc == 5 ? argv[4] : "hot";
    if (dataset != "hot" && dataset != "full")
        throw std::invalid_argument("Expected hot or full");
    if (t.lines != 3072 || t.warmup > 512)
        throw std::invalid_argument("Expected Beach scan");
    if (mode != "owner" && mode != "rotate" && mode != "6+2" && mode != "5+3" && mode != "4+4")
        throw std::invalid_argument("Invalid schedule");
    const bool own = mode == "owner" || mode == "rotate", hot = dataset == "hot";
    const int p = own ? 8 : mode[0] - '0', s = own ? 8 : 8 - p;
    const size_t warm = hot ? 512 : t.warmup, n = hot ? t.lines : t.lines - warm, m = t.stride;
    int cpus[8]{};
#pragma omp parallel num_threads(8)
    {
        cpu_set_t mask;
        int i = omp_get_thread_num();
        cpus[i] = sched_getaffinity(0, sizeof(mask), &mask) == 0 && CPU_COUNT(&mask) == 1 ? sched_getcpu() : -1;
    }
    std::ofstream binding(t.directory / "cpus");
    binding.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < 8; i++)
        binding << cpus[i] << (i == 7 ? '\n' : ' ');
    std::vector<double> y(n * t.config.pixels), pre(warm * t.config.pixels);
    std::vector<Stamp> stamps(n * 8);
    std::ofstream f(t.directory / "rates"), g(t.directory / "events"), l(t.directory / "latency");
    for (auto *file : {&f, &g, &l})
        file->exceptions(std::ios::failbit | std::ios::badbit);
    const auto noop = [](auto, int, E) {};
    const bool profile = std::getenv("PROFILE_OWNER");
    int sample = 0;
    for (int r = 0; r < (profile ? 16 : 10); r++) {
        HotPipeline pipe{t.config, t.weights, {p, s}};
        auto run = [&](bool before, auto observe) {
            auto input = std::span(t.scan).subspan((hot || before) ? 0 : warm * m, (before ? warm : n) * m);
            auto dest = std::span(before ? pre : y);
            auto w = hot ? 8 : (before ? warm : n);
            return own ? pipe.owned(input, dest, observe, w, mode == "rotate" ? 1 : 0)
                       : pipe.run(input, dest, observe, w);
        };
        if (run(true, noop) != warm - t.warmup)
            return 3;
        if (profile || r % 5 < 2) {
            auto start = Clock::now();
            auto count = run(false, noop);
            double sec = std::chrono::duration<double>(Clock::now() - start).count();
            if (count != n)
                return 4;
            f << std::setprecision(12) << n / sec << std::endl;
            std::cout << mode << ",20," << ++sample << ',' << sec * 1e6 / n << ',' << n / sec << std::endl;
        } else {
            const bool detail = r % 5 == 4;
            if (run(false, [&](size_t i, int id, E e) {
                    if (detail || (id == (own ? 0 : s) && e == E::wait) || (id == 0 && e == E::finish))
                        stamps[id * n + i].t[int(e)] =
                            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
                                .count();
                }) != n)
                return 5;
            for (size_t i = 0; i < n; i++) {
                if (!detail)
                    l << stamps[i].t[int(E::finish)] - stamps[(own ? 0 : s) * n + i].t[int(E::wait)] << '\n';
                else
                    for (int j = 0; j < 8; j++) {
                        for (auto v : stamps[j * n + i].t)
                            g << v << ' ';
                        g << '\n';
                    }
            }
        }
    }
    std::ofstream scores{t.directory / "scores", std::ios::binary};
    scores.exceptions(std::ios::failbit | std::ios::badbit);
    scores.write(reinterpret_cast<const char *>(y.data()), y.size() * sizeof(double));
    scores.close();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
