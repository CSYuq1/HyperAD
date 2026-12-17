// B16 分数标准化的全幅顺序回放。吞吐、延迟、阶段事件独立采集。
#include "hyperad/benchmarks/erx/trial.hpp"
#include "hyperad/erx/normalization/score_stream.hpp"
#include <Eigen/Core>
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
void measure(const Trial &t, Calibration policy, const std::string &name) {
    auto dir = t.directory / name;
    std::filesystem::create_directories(dir);
    std::ofstream rate{dir / "rate.csv"}, delay{dir / "latency.csv"}, events{dir / "events.csv"},
        file{dir / "scores.bin", std::ios::binary};
    for (auto *f : {&rate, &delay, &events, &file})
        f->exceptions(std::ios::badbit | std::ios::failbit);
    rate << "round,us_per_line,lines_per_s\n";
    delay << "round,line,submit_ns,start_ns,finish_ns\n";
    events << "round,line,thread,wait,active,projected,local,merge,stats,updated,factored,solve,prepared,"
              "solved,done,joined,normalize,finish\n";
    const auto lines = t.lines - t.warmup, offset = t.warmup * t.stride;
    constexpr int workers = 8, leader = 2;
    std::vector<double> scores(t.lines * t.config.pixels, -12345.);
    std::vector<Trace> trace(lines * workers);
    auto replay = [&](Probe mode) {
        auto scan = std::span{t.scan};
        ScoreStream stream{t.config, t.weights, scan.first(offset), policy};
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
            auto &p = trace[leader * lines + i].ns;
            delay << r << ',' << i + t.warmup + 1 << ',' << p[0] << ',' << p[1] << ','
                  << trace[i].ns[static_cast<int>(Point::finish)] << '\n';
        }
    }
    for (int r = 1; r <= 2; ++r) {
        replay(Probe::stages);
        for (size_t i = 0; i < lines; ++i)
            for (int j = 0; j < workers; ++j) {
                events << r << ',' << i + t.warmup + 1 << ',' << j;
                for (auto v : trace[j * lines + i].ns)
                    events << ',' << v;
                events << '\n';
            }
    }
    file.write(reinterpret_cast<const char *>(scores.data()), scores.size() * sizeof(double));
    for (auto *f : {&rate, &delay, &events, &file})
        f->close();
}
} // namespace
// 可单独回放 A 到 G 或依次执行全部配置。
int main(int argc, char **argv) try {
    if (argc < 3 || argc > 4)
        throw std::invalid_argument("erx_normalization scan.bin out [all|A|B|C|D|E|F|G]");
    Trial t{3, argv};
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    const std::string choice = argc == 4 ? argv[3] : "all";
    bool ran = false;
    for (int j = 0; j < 7; ++j) {
        const std::string name(1, 'A' + j);
        if (choice != "all" && choice != name)
            continue;
        measure(t, static_cast<Calibration>(j), name);
        ran = true;
    }
    if (!ran)
        throw std::invalid_argument("Unknown score calibration");
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
