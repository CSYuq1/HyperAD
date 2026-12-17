// 循环回放八行，测量 SMT 分工及两组组长的等待与计算时间。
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
    Clock::time_point wait, active, prepared, done, finish;
};
} // namespace

// 预热、吞吐和阶段回放分开计时，实时打印每轮吞吐。
int main(int argc, char **argv) try {
    if (argc != 3 && argc != 5)
        throw std::invalid_argument("Usage: erx_hot_smt d20.bin output [producers scorers]");
    Trial t{3, argv};
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    const int p = argc == 5 ? std::stoi(argv[3]) : 8, s = argc == 5 ? std::stoi(argv[4]) : 6;
    if (!std::ranges::any_of(hot_teams, [&](HotTeam team) { return team.producers == p && team.scorers == s; }))
        throw std::invalid_argument("Unknown team; use 6+2, 5+3, 4+4 or 8+1..8+8");
    const auto mode = std::to_string(p) + "+" + std::to_string(s);
    const size_t n = t.lines, m = t.stride, warm = 512, w = 8;
    if (n != 3072 || t.warmup > 512)
        throw std::invalid_argument("Expected Beach scan");
    int cpus[16]{};
#pragma omp parallel num_threads(p + s)
    {
        cpu_set_t mask;
        int i = omp_get_thread_num();
        cpus[i] = sched_getaffinity(0, sizeof(mask), &mask) == 0 && CPU_COUNT(&mask) == 1 ? sched_getcpu() : -1;
    }
    std::ofstream binding(t.directory / "cpus");
    binding.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < p + s; i++)
        binding << cpus[i] << (i + 1 == p + s ? '\n' : ' ');
    std::vector<double> y(n * t.config.pixels);
    std::vector<Stamp> stamps(n * 2);
    std::ofstream f(t.directory / "rates"), g(t.directory / "events"), l(t.directory / "latency");
    for (auto *file : {&f, &g, &l})
        file->exceptions(std::ios::failbit | std::ios::badbit);
    const auto noop = [](auto, int, E) {};
    const bool profile = std::getenv("PROFILE_HOT");
    int sample = 0;
    for (int r = 0; r < (profile ? 16 : 10); r++) {
        HotPipeline pipe{t.config, t.weights, {p, s}};
        auto input = std::span(t.scan);
        auto output = std::span(y);
        if (pipe.run(input.first(warm * m), output.first(warm * t.config.pixels), noop, w) != warm - t.warmup)
            return 3;
        if (profile || r % 5 < 2) {
            auto start = Clock::now();
            auto count = pipe.run(input, output, noop, w);
            double sec = std::chrono::duration<double>(Clock::now() - start).count();
            if (count != n)
                return 4;
            f << std::setprecision(12) << n / sec << std::endl;
            std::cout << mode << ",20," << ++sample << ',' << sec * 1e6 / n << ',' << n / sec << std::endl;
        } else if (r % 5 < 4) {
            pipe.run(
                input, output,
                [&](size_t i, int id, E e) {
                    if (id == s && e == E::wait)
                        stamps[i].wait = Clock::now();
                    if (id == 0 && e == E::finish)
                        stamps[i + n].finish = Clock::now();
                },
                w);
            for (size_t i = 0; i < n; i++)
                l << std::chrono::duration_cast<std::chrono::nanoseconds>(stamps[i + n].finish - stamps[i].wait)
                         .count()
                  << '\n';
        } else {
            pipe.run(
                input, output,
                [&](size_t i, int id, E e) {
                    if (id != 0 && id != s)
                        return;
                    auto &a = stamps[id ? i : n + i];
                    if (e == E::wait)
                        a.wait = Clock::now();
                    if (e == E::active)
                        a.active = Clock::now();
                    if (e == E::prepared)
                        a.prepared = Clock::now();
                    if (e == E::done)
                        a.done = Clock::now();
                    if (e == E::finish)
                        a.finish = Clock::now();
                },
                w);
            for (size_t i = 0; i < n; i++) {
                for (size_t j : {i, n + i}) {
                    auto &a = stamps[j];
                    for (auto v : {a.active - a.wait, a.finish - a.active, a.finish - a.done})
                        g << std::chrono::duration_cast<std::chrono::nanoseconds>(v).count() << ' ';
                }
                g << '\n';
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
