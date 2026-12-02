#pragma once

#include "hyperad/erx/erx_config.hpp"
#include <Eigen/Cholesky>
#include <Eigen/SparseCore>
#include <cmath>
#include <span>
#include <stdexcept>

namespace hyperad::benchmark {

// 吞吐量实验的固定投影内核，D 同时决定均值、协方差与三角求解的类型。
template<int D>
class FixedEigenErx {
    using Line = Eigen::Matrix<double, D, Eigen::Dynamic>;
    using Covariance = Eigen::Matrix<double, D, D>;
    using Mean = Eigen::Matrix<double, D, 1>;
    ErxConfig config_;  // 当前流的行宽、波段数与更新规则。
    Eigen::SparseMatrix<double, Eigen::RowMajor> projection_;  // D 行，每列对应一个输入波段。
    Line projected_, centered_;  // 每列一个像素；中心化工作区还用于原地前代。
    Mean mean_;  // 跨行背景均值。
    Covariance covariance_, line_cov_;  // 背景及单行工作矩阵，只使用下三角。
    Eigen::LLT<Covariance> factor_;  // 背景的下三角分解。
    std::size_t seen_ = 0;  // 已消费的行数。

public:
    // 输入文件已校验尺寸；weights 为 Python 的 D × bands 行优先投影矩阵。
    FixedEigenErx(ErxConfig config, std::span<const double> weights)
        : config_(config), projected_(D, config.pixels), centered_(D, config.pixels) {
        if (config.projection_dims != D || weights.size() != D * config.bands)
            throw std::invalid_argument("Fixed projection shape mismatch");
        using Weights = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        projection_ = Eigen::Map<const Weights>{weights.data(), D, static_cast<Eigen::Index>(config.bands)}.sparseView();
    }

    // 处理连续的像素光谱，预热完成后写出逐像素马氏距离。
    bool process_line(std::span<const double> input, std::span<double> output) {
        const Eigen::Index pixels = config_.pixels;  // 当前行包含的像素数。
        if (input.size() != config_.pixels * config_.bands || output.size() != config_.pixels)
            throw std::invalid_argument("Invalid ERX line size");
        projected_.noalias() = projection_ * Eigen::Map<const Eigen::MatrixXd>{
            input.data(), static_cast<Eigen::Index>(config_.bands), pixels};
        const Mean line_mean = projected_.rowwise().mean();  // 当前行的 D 维均值。
        centered_ = projected_.colwise() - line_mean;
        line_cov_.setZero();
        line_cov_.template selfadjointView<Eigen::Lower>().rankUpdate(centered_, 1.0 / (pixels - 1));
        constexpr double ridge = 1e-5;  // 行协方差及分解前各加一次。
        line_cov_.diagonal().array() += ridge;
        if (seen_++ == 0) {
            mean_ = line_mean;
            covariance_ = line_cov_;
        } else {
            mean_ -= (mean_ - line_mean) * config_.momentum;
            covariance_ -= (covariance_ - line_cov_) * config_.momentum;
        }
        if (seen_ < config_.buffer_len) return false;
        line_cov_ = covariance_;
        line_cov_.diagonal().array() += ridge;
        factor_.compute(line_cov_);
        if (factor_.info() != Eigen::Success) throw std::domain_error("ERX Cholesky failed");
        centered_ = projected_.colwise() - mean_;
        factor_.matrixL().solveInPlace(centered_);
        Eigen::Map<Eigen::RowVectorXd> scores{output.data(), pixels};  // 调用方的输出缓冲区。
        scores = centered_.colwise().norm();
        if (config_.normalise_md) {
            scores.array() -= scores.mean();
            scores /= std::sqrt(scores.squaredNorm() / pixels);
        }
        return true;
    }
};

}  // namespace hyperad::benchmark
