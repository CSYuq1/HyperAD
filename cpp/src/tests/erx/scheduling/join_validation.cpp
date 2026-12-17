// 逐行稠密投影与直接协方差参考，覆盖隔行采样、旧模型评分、尾块与末行更新。
#include "aot_d20.hpp"
#include "hyperad/erx/scheduling/join.hpp"
#include <Eigen/Cholesky>
#include <cmath>
#include <iostream>
#include <omp.h>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>
namespace {
using namespace hyperad::detail;
// 直接使用整行样本，独立于并行分块合并及版本选择实现。
void check(bool normalize) {
    constexpr int n = 37, history = 4, lines = 257;
    hyperad::ErxConfig cfg{.bands = 108,
                           .pixels = n,
                           .buffer_len = history + 1,
                           .projection_dims = 20,
                           .normalise_md = normalize};
    std::vector<double> input((lines + history) * 108 * n);
    std::mt19937 rng{23};
    std::normal_distribution<double> normal;
    for (auto &v : input)
        v = normal(rng);
    Eigen::Map<const Eigen::Matrix<double, 20, 108, Eigen::RowMajor>> w(AotPixelD20::weights.data());
    Eigen::MatrixXd z = w * Eigen::Map<const Eigen::MatrixXd>(input.data(), 108, n * (lines + history));
    constexpr int k = 16;
    Eigen::MatrixXd cov;
    Eigen::VectorXd mean;
    Eigen::MatrixXd ref(n, lines);
    const auto eye = 1e-5 * Eigen::MatrixXd::Identity(20, 20);
    for (int i = -history; i < lines; ++i) {
        auto x = z.middleCols((i + history) * n, n);
        auto score = [&] {
            Eigen::LLT<Eigen::MatrixXd> llt(cov + eye);
            Eigen::MatrixXd y = llt.matrixL().solve(x.colwise() - mean);
            auto a = ref.col(i);
            a = y.colwise().norm().transpose();
            if (normalize) {
                a.array() -= a.mean();
                a /= std::sqrt(a.squaredNorm() / n);
            }
        };
        if (i >= 0)
            score();
        if (i < 0 || i % k == 0) {
            Eigen::VectorXd m = x.rowwise().mean();
            Eigen::MatrixXd d = x.colwise() - m;
            Eigen::MatrixXd c = d * d.transpose() / (n - 1) + eye;
            if (i == -history) {
                mean = m;
                cov = c;
            } else {
                mean = .9 * mean + .1 * m;
                cov = .9 * cov + .1 * c;
            }
        }
    }
    for (auto p : {Join::tree, Join::last, Join::steal, Join::ring, Join::sleep, Join::spin}) {
        for (auto mode : {Probe::off, Probe::latency, Probe::stages}) {
            auto scan = std::span{input};
            JoinStream run{cfg, AotPixelD20::weights, scan.first(history * n * 108), p};
            std::vector<double> out(n * lines);
            std::vector<JoinTrace> trace(lines * ((p == Join::sleep || p == Join::spin) ? 9 : 8));
            run.run(scan.subspan(history * n * 108), out, mode, trace);
            for (int j = 0; j < n * lines; ++j)
                if (!(std::abs(out[j] - ref.data()[j]) < 1e-9))
                    throw std::runtime_error("Join reference mismatch");
            if (mode != Probe::off)
                for (int i = 0; i < lines; ++i) {
                    if (bool(trace[i].finish) == bool(trace[i + lines].finish))
                        throw std::runtime_error("Expected one output per line");
                }
        }
    }
}
} // namespace
// 限制 Eigen 内部线程，只测试调度层的并行性。
int main() {
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    check(false);
    check(true);
    std::cout << "Join parity passed\n";
}
