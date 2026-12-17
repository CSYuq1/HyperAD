// 独立回放无探针吞吐、提交到出分延迟、逐线程阶段事件，输出原始数据。
#include "hyperad/benchmarks/erx/trial.hpp"
#include "hyperad/erx/pipeline/local41.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace hyperad::detail;
using hyperad::benchmarks::Trial;
using Clock = std::chrono::steady_clock;
using Event = LocalEvent;
struct alignas(64) Stamp {
    std::array<Clock::time_point, static_cast<std::size_t>(Event::count)> at{};
};

// 同步排空预热行，每轮从全新背景开始，包含有效区间的填充和排空。
template<class Observe>
double replay(const Trial& trial, LocalMode mode, std::span<double> scores, Observe observe) {
    Local41 detector{trial.config, trial.weights, mode};
    const auto scan = std::span{trial.scan};
    const auto in = trial.warmup * trial.stride;
    const auto out = trial.warmup * trial.config.pixels;
    if (detector.run(scan.first(in), scores.first(out), [](auto, int, Event) {}) != 0)
        throw std::runtime_error("Early scores");
    const auto begin = Clock::now();
    const auto count = detector.run(scan.subspan(in), scores.subspan(out), observe);
    const auto duration = Clock::now() - begin;
    if (count != trial.lines - trial.warmup) throw std::runtime_error("Missing scores");
    return std::chrono::duration<double, std::micro>(duration).count() / count;
}

// 逐行时间戳基于同一个单调时钟，0 表示该线程不执行此阶段。
long long ns(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

// 每种配置独立写出速率、逐行延迟、线程阶段原始时间戳和末轮分数。
void measure(const Trial& trial, LocalMode mode, const std::string& name) {
    const auto dir = trial.directory / name;
    std::filesystem::create_directories(dir);
    std::ofstream rates{dir / "rate.csv"}, latency{dir / "latency.csv"}, events{dir / "events.csv"};
    for (auto* f : {&rates, &latency, &events}) f->exceptions(std::ios::badbit | std::ios::failbit);
    rates << "round,us_per_line,lines_per_s\n";
    latency << "round,line,submit_ns,start_ns,finish_ns\n";
    events << "round,line,thread,wait,active,prepared,stats,updated,factored,solve,solved,done,joined,finish\n";
    const auto lines = trial.lines - trial.warmup;
    constexpr int workers = 5;
    std::vector<double> scores(trial.lines * trial.config.pixels, -12345.);
    std::vector<Stamp> stamps(lines * workers);
    std::vector<long long> delays;
    for (int round = 1; round <= 5; ++round) {
        const double us = replay(trial, mode, scores, [](auto, int, Event) {});
        rates << round << ',' << std::setprecision(10) << us << ',' << 1e6/us << '\n';
        std::cout << name << ",20," << round << ',' << std::setprecision(9) << us << ',' << 1e6/us << std::endl;

        // 每条线只在生产组长和评分组长上采集三个时刻，辅助线程不读钟。
        replay(trial, mode, scores, [&](std::size_t i, int id, Event e) {
            if ((id == 1 && (e == Event::wait || e == Event::active)) ||
                (id == 0 && e == Event::finish))
                stamps[id*lines+i].at[static_cast<std::size_t>(e)] = Clock::now();
        });
        for (std::size_t i = 0; i < lines; ++i) {
            const auto& p = stamps[lines+i].at;
            const auto a = ns(p[static_cast<std::size_t>(Event::wait)]);
            const auto b = ns(p[static_cast<std::size_t>(Event::active)]);
            const auto c = ns(stamps[i].at[static_cast<std::size_t>(Event::finish)]);
            latency << round << ',' << trial.warmup+i+1 << ',' << a << ',' << b << ',' << c << '\n';
            delays.push_back(c-a);
        }
    }
    std::sort(delays.begin(), delays.end());
    std::cerr << name << " latency us P50=" << delays[(delays.size()-1)/2]/1000.
              << " P99=" << delays[(delays.size()*99-1)/100]/1000. << '\n';
    for (int round = 1; round <= 2; ++round) {
        replay(trial, mode, scores, [&](std::size_t i, int id, Event e) {
            stamps[id*lines+i].at[static_cast<std::size_t>(e)] = Clock::now();
        });
        for (std::size_t i = 0; i < lines; ++i) {
            for (int id = 0; id < workers; ++id) {
                events << round << ',' << trial.warmup+i+1 << ',' << id;
                for (auto t : stamps[id*lines+i].at) events << ',' << ns(t);
                events << '\n';
            }
        }
    }
    rates.close();
    latency.close();
    events.close();
    std::ofstream file{dir / "scores.bin", std::ios::binary};
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(scores.data()), scores.size() * sizeof(double));
    file.close();
}
} // namespace

// CLion 默认运行全部对照，独立进程可指定单个变体。
int main(int argc, char** argv) try {
    if (argc != 3 && argc != 4)
        throw std::invalid_argument("Usage: erx_local41 d20.bin output_dir [control|fused|balanced|all]");
    const std::string_view selected = argc == 4 ? argv[3] : "all";
    const Trial trial{3, argv};
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    bool ran = false;
    for (auto mode : {LocalMode::control, LocalMode::fused, LocalMode::balanced}) {
        const std::string name = mode == LocalMode::control ? "control" :
                                 mode == LocalMode::fused ? "fused" : "balanced";
        if (selected != "all" && selected != name) continue;
        const auto cuts = Local41::partition(trial.config.pixels, mode);
        std::cerr << name << " pixels";
        for (int j = 0; j < 4; ++j) std::cerr << ' ' << cuts[j+1]-cuts[j];
        std::cerr << '\n';
        measure(trial, mode, name);
        ran = true;
    }
    if (!ran) throw std::invalid_argument("Unknown Local 4+1 experiment");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
