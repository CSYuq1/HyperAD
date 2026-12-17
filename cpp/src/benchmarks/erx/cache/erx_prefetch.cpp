// 独立回放无探针吞吐、提交到出分延迟、逐线程阶段事件，输出原始数据。
#include "hyperad/benchmarks/erx/trial.hpp"
#include "hyperad/erx/cache/prefetch_pipeline.hpp"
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
using Event = PrefetchEvent;
struct Case {
    std::string_view name;
    PrefetchPlan plan;
};
constexpr Case cases[] = {
    {"off", {Prefetch::off, 0}},
    {"A1", {Prefetch::whole, 1}}, {"A2", {Prefetch::whole, 2}}, {"A4", {Prefetch::whole, 4}},
    {"B4", {Prefetch::prefix, 4}}, {"B16", {Prefetch::prefix, 16}}, {"B32", {Prefetch::prefix, 32}},
    {"C2", {Prefetch::rolling, 2}}, {"C4", {Prefetch::rolling, 4}}, {"C8", {Prefetch::rolling, 8}},
    {"C16", {Prefetch::rolling, 16}}, {"C32", {Prefetch::rolling, 32}},
    {"D4", {Prefetch::staggered, 4}}, {"D16", {Prefetch::staggered, 16}}, {"D32", {Prefetch::staggered, 32}},
    {"E32", {Prefetch::projected, 32}}, {"E128", {Prefetch::projected, 128}}, {"E452", {Prefetch::projected, 452}}
};

struct alignas(64) Stamp {
    std::array<Clock::time_point, static_cast<std::size_t>(Event::count)> at{};
};

// 同步排空预热行，每轮从全新背景开始，包含有效区间的填充和排空。
template<class Observe>
double replay(const Trial& trial, FusedTeam team, PrefetchPlan plan, std::span<double> scores, Observe observe) {
    PrefetchPipeline detector{trial.config, trial.weights, team, plan};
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
void measure(const Trial& trial, FusedTeam team, PrefetchPlan plan, const std::string& name) {
    const auto dir = trial.directory / name;
    std::filesystem::create_directories(dir);
    std::ofstream rates{dir / "rate.csv"}, latency{dir / "latency.csv"}, events{dir / "events.csv"};
    for (auto* f : {&rates, &latency, &events}) f->exceptions(std::ios::badbit | std::ios::failbit);
    rates << "round,us_per_line,lines_per_s\n";
    latency << "round,line,submit_ns,start_ns,finish_ns\n";
    events << "round,line,thread,wait,active,prepared,stats,updated,factored,solve,solved,done,joined,finish,queued,issuing,issued\n";
    const auto lines = trial.lines - trial.warmup;
    const int workers = team.producers + team.scorers;
    std::vector<double> scores(trial.lines * trial.config.pixels, -12345.);
    std::vector<Stamp> stamps(lines * workers);
    std::vector<long long> delays;
    for (int round = 1; round <= 5; ++round) {
        const double us = replay(trial, team, plan, scores, [](auto, int, Event) {});
        rates << round << ',' << std::setprecision(10) << us << ',' << 1e6/us << '\n';
        std::cout << name << ",20," << round << ',' << std::setprecision(9) << us << ',' << 1e6/us << std::endl;

        // 每条线只在生产组长和评分组长上采集三个时刻，辅助线程不读钟。
        replay(trial, team, plan, scores, [&](std::size_t i, int id, Event e) {
            if ((id == team.scorers && (e == Event::wait || e == Event::active)) ||
                (id == 0 && e == Event::finish))
                stamps[id*lines+i].at[static_cast<std::size_t>(e)] = Clock::now();
        });
        for (std::size_t i = 0; i < lines; ++i) {
            const auto& p = stamps[team.scorers*lines+i].at;
            const auto a = ns(p[static_cast<std::size_t>(Event::wait)]);
            const auto b = ns(p[static_cast<std::size_t>(Event::active)]);
            const auto c = ns(stamps[i].at[static_cast<std::size_t>(Event::finish)]);
            latency << round << ',' << trial.warmup+i+1 << ',' << a << ',' << b << ',' << c << '\n';
            delays.push_back(c-a);
        }
    }
    std::sort(delays.begin(), delays.end());
    std::cerr << name << " latency us P50=" << delays[(delays.size()-1)/2]/1000.
              << " P99=" << delays[(delays.size()*99-1)/100]/1000.
              << " P99.9=" << delays[(delays.size()*999-1)/1000]/1000. << '\n';
    for (int round = 1; round <= 2; ++round) {
        replay(trial, team, plan, scores, [&](std::size_t i, int id, Event e) {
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
// 仅在 perf stat 模式握手。把文件加载、首次触页和结果输出排除在计数窗口外。
void profile(const Trial& trial, FusedTeam team, PrefetchPlan plan, bool gated) {
    std::vector<double> scores(trial.lines*trial.config.pixels, -12345.);
    const auto empty = [](auto, int, Event) {};
    replay(trial, team, plan, scores, empty);
    std::ofstream ctl;
    std::ifstream ack;
    if (gated) {
        ctl.open(trial.directory/"ctl");
        ack.open(trial.directory/"ack");
    }
    const auto command = [&](const char* text) {
        if (!gated) return;
        ctl << text << std::endl;
        std::string reply;
        if (!(ack >> std::ws, std::getline(ack, reply)) || (reply != "ack" && reply != std::string("\0ack", 4))) throw std::runtime_error("perf control failed");
    };
    command("enable");
    double us = 0;
    for (int i = 0; i < 12; ++i) us += replay(trial, team, plan, scores, empty);
    command("disable");
    std::cout << "profile us/line " << us/12 << std::endl;
    std::ofstream file{trial.directory/"scores.bin", std::ios::binary};
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(scores.data()), scores.size()*sizeof(double));
}
} // namespace

// 默认回放 6+2 的全部距离。单组采样与常规测速走相同的无探针路径。
int main(int argc, char** argv) try {
    if (argc < 3 || argc > 6)
        throw std::invalid_argument("Usage: erx_prefetch d20.bin output [6+2|7+1] [all|off|A1|...] [stat|ibs]");
    const std::string_view split = argc > 3 ? argv[3] : "6+2";
    const std::string_view name = argc > 4 ? argv[4] : "all";
    const std::string_view mode = argc > 5 ? argv[5] : "bench";
    if (split != "6+2" && split != "7+1") throw std::invalid_argument("Invalid thread split");
    if (mode != "bench" && ((mode != "stat" && mode != "ibs") || name == "all"))
        throw std::invalid_argument("Invalid profile selection");
    const FusedTeam team{split[0]-'0', split[2]-'0'};
    const Trial trial{3, argv};
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    bool ran = false;
    for (const auto& item : cases) {
        if (name != "all" && name != item.name) continue;
        if (mode == "bench") measure(trial, team, item.plan, std::string{item.name});
        else profile(trial, team, item.plan, mode == "stat");
        ran = true;
    }
    if (!ran) throw std::invalid_argument("Invalid prefetch case");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
