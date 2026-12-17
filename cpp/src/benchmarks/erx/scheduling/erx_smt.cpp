// SMT 线程配比。独立回放无探针吞吐、提交到出分延迟、逐线程阶段事件，输出原始数据。
#include "hyperad/benchmarks/erx/trial.hpp"
#include "hyperad/erx/scheduling/smt_pipeline.hpp"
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
#ifdef __linux__
#include <sched.h>
#endif
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace hyperad::detail;
using hyperad::benchmarks::Trial;
using Clock = std::chrono::steady_clock;
using Event = SmtEvent;
struct alignas(64) Stamp {
    std::array<Clock::time_point, static_cast<std::size_t>(Event::count)> at{};
};

// 同步排空预热行，每轮从全新背景开始，包含有效区间的填充和排空。
template<class Observe>
double replay(const Trial& trial, SmtTeam team, std::span<double> scores, Observe observe) {
    SmtPipeline detector{trial.config, trial.weights, team};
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
void measure(const Trial& trial, SmtTeam team, const std::string& name) {
    const auto dir = trial.directory / name;
    std::filesystem::create_directories(dir);
    std::ofstream rates{dir / "rate.csv"}, latency{dir / "latency.csv"}, events{dir / "events.csv"};
    for (auto* f : {&rates, &latency, &events}) f->exceptions(std::ios::badbit | std::ios::failbit);
    rates << "round,us_per_line,lines_per_s\n";
    latency << "round,line,submit_ns,start_ns,finish_ns\n";
    events << "round,line,thread,wait,active,prepared,stats,updated,factored,solve,solved,done,joined,finish\n";
    const auto lines = trial.lines - trial.warmup;
    const int workers = team.producers + team.scorers;
#ifdef __linux__
    // 在计时外确认每个线程的实际 CPU 和允许的 CPU 数量。
    std::array<int, 16> cpus{}, widths{};
    #pragma omp parallel num_threads(workers)
    {
        const auto id = omp_get_thread_num();
        cpu_set_t mask;
        cpus[id] = sched_getcpu();
        widths[id] = sched_getaffinity(0, sizeof(mask), &mask) ? -1 : CPU_COUNT(&mask);
    }
    std::ofstream placement{dir / "placement.csv"};
    placement.exceptions(std::ios::badbit | std::ios::failbit);
    placement << "thread,cpu,allowed_count\n";
    for (int i = 0; i < workers; ++i)
        placement << i << ',' << cpus[i] << ',' << widths[i] << '\n';
    placement.close();
#endif
    std::vector<double> scores(trial.lines * trial.config.pixels, -12345.);
    std::vector<Stamp> stamps(lines * workers);
    std::vector<long long> delays;
    for (int round = 1; round <= 5; ++round) {
        const double us = replay(trial, team, scores, [](auto, int, Event) {});
        rates << round << ',' << std::setprecision(10) << us << ',' << 1e6/us << '\n';
        std::cout << name << ",20," << round << ',' << std::setprecision(9) << us << ',' << 1e6/us << std::endl;

        // 每条线只在生产组长和评分组长上采集三个时刻，辅助线程不读钟。
        replay(trial, team, scores, [&](std::size_t i, int id, Event e) {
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
        replay(trial, team, scores, [&](std::size_t i, int id, Event e) {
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

// 默认比较 12+2，亦可指定单一组名以独立进程启动。
int main(int argc, char** argv) try {
    if (argc != 3 && argc != 4)
        throw std::invalid_argument("Usage: erx_smt d20.bin output_dir [12+2|other team|all]");
    const std::string_view selected = argc == 4 ? argv[3] : "12+2";
    const Trial trial{3, argv};
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    bool ran = false;
    for (auto team : smt_teams) {
        const auto name = std::to_string(team.producers) + "+" + std::to_string(team.scorers);
        if (selected != "all" && selected != name) continue;
        measure(trial, team, name);
        ran = true;
    }
    if (!ran) throw std::invalid_argument("Unknown hybrid configuration");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
