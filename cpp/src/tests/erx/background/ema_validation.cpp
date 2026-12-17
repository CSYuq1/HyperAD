// 逐行稠密投影与直接协方差参考，覆盖隔行采样、旧模型评分、尾块与末行更新。
#include "aot_d20.hpp"
#include "hyperad/erx/background/ema.hpp"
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
    for (int k = 1; k <= 128; k *= 2)
        for (bool lag : {false, true}) {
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
                if (lag && i >= 0)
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
                if (!lag && i >= 0)
                    score();
            }
            for (auto p : {Policy::A, Policy::B, Policy::C, Policy::D, Policy::E}) {
                if ((p != Policy::A) != lag)
                    continue;
                auto scan = std::span{input};
                EmaStream run{cfg, AotPixelD20::weights, scan.first(history * n * 108), p, k};
                std::vector<double> out(n * lines);
                run.run(scan.subspan(history * n * 108), out);
                for (int j = 0; j < n * lines; ++j)
                    if (!(std::abs(out[j] - ref.data()[j]) < 1e-9))
                        throw std::runtime_error("EMA reference mismatch");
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
    std::cout << "EMA parity passed\n";
}
