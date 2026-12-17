// B16 汇合策略的全幅顺序回放。吞吐、延迟、阶段事件独立采集。
#include "hyperad/benchmarks/erx/trial.hpp"
#include "hyperad/erx/scheduling/join.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace hyperad::detail;
using hyperad::benchmarks::Trial;
using Clock = std::chrono::steady_clock;

// 每次只建模历史区，不提前访问有效区。
void measure(const Trial &t, Join policy, const std::string &name) {
    auto dir = t.directory / name;
    std::filesystem::create_directories(dir);
    std::ofstream rate{dir / "rate.csv"}, delay{dir / "latency.csv"}, events{dir / "events.csv"},
        file{dir / "scores.bin", std::ios::binary};
    for (auto *f : {&rate, &delay, &events, &file})
        f->exceptions(std::ios::badbit | std::ios::failbit);
    rate << "round,us_per_line,lines_per_s\n";
    delay << "round,line,submit_ns,start_ns,finish_ns\n";
    events << "round,line,thread,submit,active,finish,project,local,merge,ema,llt,center,solve,norm,"
              "normalize,start_wait,join_wait,model_wait,dispatch,blocks,parks\n";
    const auto lines = t.lines - t.warmup, offset = t.warmup * t.stride;
    const int workers = (policy == Join::sleep || policy == Join::spin) ? 9 : 8;
    std::vector<double> scores(t.lines * t.config.pixels, -12345.);
    std::vector<JoinTrace> trace(lines * workers);
    auto replay = [&](Probe mode) {
        auto scan = std::span{t.scan};
        JoinStream stream{t.config, t.weights, scan.first(offset), policy};
        if (mode != Probe::off)
            std::fill(trace.begin(), trace.end(), JoinTrace{});
        auto start = Clock::now();
        stream.run(scan.subspan(offset), std::span{scores}.subspan(t.warmup * t.config.pixels), mode, trace);
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / lines;
    };
    for (int r = 1; r <= 5; ++r) {
        double us = replay(Probe::off);
        rate << r << ',' << std::setprecision(10) << us << ',' << 1e6 / us << '\n';
        std::cout << name << ",20," << r << ',' << us << ',' << 1e6 / us << std::endl;
        replay(Probe::latency);
        for (size_t i = 0; i < lines; ++i) {
            auto submit = trace[2 * lines + i].submit, active = trace[2 * lines + i].active;
            if (policy == Join::ring)
                for (int j = 3; j < 8; ++j) {
                    submit = std::min(submit, trace[j * lines + i].submit);
                    active = std::min(active, trace[j * lines + i].active);
                }
            auto finish = std::max(trace[i].finish, trace[lines + i].finish);
            delay << r << ',' << i + t.warmup + 1 << ',' << submit << ',' << active << ',' << finish << '\n';
        }
    }
    for (int r = 1; r <= 2; ++r) {
        replay(Probe::stages);
        for (size_t i = 0; i < lines; ++i)
            for (int j = 0; j < workers; ++j) {
                events << r << ',' << i + t.warmup + 1 << ',' << j;
                const auto &z = trace[j * lines + i];
                for (auto v :
                     {z.submit, z.active, z.finish, z.project, z.local, z.merge, z.ema, z.llt, z.center,
                      z.solve, z.norm, z.normalize, z.start_wait, z.join_wait, z.model_wait, z.dispatch})
                    events << ',' << v;
                events << ',' << z.blocks << ',' << z.parks << '\n';
            }
    }
    file.write(reinterpret_cast<const char *>(scores.data()), scores.size() * sizeof(double));
    for (auto *f : {&rate, &delay, &events, &file})
        f->close();
}
} // namespace
// 默认逐项运行，支持独立进程指定单一方案。
int main(int argc, char **argv) try {
    if (argc < 3 || argc > 4)
        throw std::invalid_argument("erx_join scan.bin out [all|A|B|C|D|E|spin]");
    Trial t{3, argv};
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    std::string choice = argc == 4 ? argv[3] : "all";
    bool ran = false;
    const std::array names{"A", "B", "C", "D", "E", "spin"};
    for (size_t j = 0; j < names.size(); ++j)
        if (choice == "all" || choice == names[j]) {
            measure(t, static_cast<Join>(j), names[j]);
            ran = true;
        }
    if (!ran)
        throw std::invalid_argument("Unknown join strategy");
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
