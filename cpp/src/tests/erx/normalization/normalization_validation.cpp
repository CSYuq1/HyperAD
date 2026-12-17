// 逐行稠密投影与直接协方差参考，覆盖隔行采样、旧模型评分、尾块与末行更新。
#include "aot_d20.hpp"
#include "hyperad/erx/normalization/score_stream.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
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
void check(int n, bool constant) {
    constexpr int history = 6, lines = 129;
    hyperad::ErxConfig cfg{.bands = 108,
                           .pixels = static_cast<size_t>(n),
                           .buffer_len = history + 1,
                           .projection_dims = 20,
                           .normalise_md = true};
    std::vector<double> input((lines + history) * 108 * n);
    std::mt19937 rng{23};
    std::normal_distribution<double> normal;
    for (auto &v : input)
        v = constant ? 0. : normal(rng);
    Eigen::Map<const Eigen::Matrix<double, 20, 108, Eigen::RowMajor>> w(AotPixelD20::weights.data());
    Eigen::MatrixXd z = w * Eigen::Map<const Eigen::MatrixXd>(input.data(), 108, n * (lines + history));
    constexpr int k = 16;
    Eigen::MatrixXd cov;
    Eigen::VectorXd mean;
    Eigen::MatrixXd ref(n, lines + history - 1);
    const auto eye = 1e-5 * Eigen::MatrixXd::Identity(20, 20);
    for (int i = -history; i < lines; ++i) {
        auto x = z.middleCols((i + history) * n, n);
        auto score = [&] {
            Eigen::LLT<Eigen::MatrixXd> llt(cov + eye);
            Eigen::MatrixXd y = llt.matrixL().solve(x.colwise() - mean);
            auto a = ref.col(i + history - 1);
            a = y.colwise().norm().transpose();
        };
        if (i > -history)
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

    // 独立参考用完全排序、原始二阶矩和历史窗口直接求平均。
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return .5 * (v[v.size() / 2] + v[(v.size() - 1) / 2]);
    };
    for (int method = 0; method < 7; ++method) {
        Eigen::MatrixXd expected(n, lines);
        Eigen::VectorXd offset = Eigen::VectorXd::Zero(n);
        std::vector<double> middle, high;
        double first = 0, second = 0;
        for (int i = 0; i < ref.cols(); ++i) {
            const Eigen::VectorXd x = ref.col(i);
            std::vector<double> sorted(x.data(), x.data() + n);
            std::sort(sorted.begin(), sorted.end());
            const double mu = x.mean();
            double center = 0, scale = 1;
            if (method == 0 || method == 3) {
                const int cut = method == 3 ? n / 20 : 0;
                Eigen::Map<const Eigen::VectorXd> v{sorted.data() + cut, n - 2 * cut};
                center = v.mean();
                scale = std::sqrt((v.array() - center).square().mean());
            } else if (method == 2) {
                center = median(sorted);
                for (auto &v : sorted)
                    v = std::abs(v - center);
                scale = 1.4826 * median(sorted);
            } else if (method == 4 && i) {
                center = first;
                scale = std::sqrt(std::max(0., second - first * first));
            } else if (method == 5 && i) {
                const int count = std::min(i, 64);
                double upper = 0;
                for (int j = i - count; j < i; ++j) {
                    center += middle[j] / count;
                    upper += high[j] / count;
                }
                scale = upper - center;
            }
            if (i >= history - 1) {
                auto dst = expected.col(i - history + 1);
                if (method == 6)
                    dst = x - offset;
                else
                    dst = (x.array() - center) / (scale > 1e-12 ? scale : 1.);
            }
            const double beta = i ? .1 : 1.;
            first = (1 - beta) * first + beta * mu;
            second = (1 - beta) * second + beta * x.squaredNorm() / n;
            middle.push_back(median(sorted));
            high.push_back(sorted[static_cast<int>(std::ceil(.95 * n)) - 1]);
            offset.array() += (x.array() - mu - offset.array()) / (i < history - 1 ? i + 1 : 128);
        }
        for (auto probe : {Probe::off, Probe::latency, Probe::stages}) {
            auto scan = std::span{input};
            ScoreStream run{cfg, AotPixelD20::weights, scan.first(history * n * 108),
                            static_cast<Calibration>(method)};
            std::vector<double> out(n * lines);
            std::vector<Trace> trace(8 * lines);
            run.run(scan.subspan(history * n * 108), out, probe, trace);
            for (int j = 0; j < n * lines; ++j)
                if (!(std::abs(out[j] - expected.data()[j]) < 1e-8))
                    throw std::runtime_error("Score mismatch in method " + std::to_string(method));
        }
    }
}
} // namespace
// 检查奇偶宽度、窗口滚动与零尺度。
int main() {
    omp_set_dynamic(0);
    Eigen::setNbThreads(1);
    check(37, false);
    check(64, false);
    check(40, true);
    std::cout << "Calibration parity passed\n";
}
