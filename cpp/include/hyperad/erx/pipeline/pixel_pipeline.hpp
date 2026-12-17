// D20 逐像素 AOT 的双缓冲流水线。投影可提前一行，背景状态只归评分线程所有。
#pragma once

#include "aot_d20.hpp"
#include "hyperad/erx/erx_config.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <exception>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <thread>

namespace hyperad::detail {
class PixelPipeline {
    using Line = Eigen::Matrix<double, 20, Eigen::Dynamic>;
    using Covariance = Eigen::Matrix<double, 20, 20>;
    using Mean = Eigen::Matrix<double, 20, 1>;

    struct alignas(64) Slot {
        std::atomic<bool> ready{false};
        Line line;
    };
    std::array<Slot, 2> slots_;
    ErxConfig config_;
    std::size_t seen_ = 0;
    Line centered_;
    Mean mean_;
    Covariance covariance_, line_cov_;
    Eigen::LLT<Covariance> factor_;

    // 与 FixedEigenErx<20> 保持相同的表达式和求值顺序，直接借用消费者持有的投影。
    bool consume(const Line& projected, double* output) {
        const Eigen::Index pixels = projected.cols();
        const Mean line_mean = projected.rowwise().mean();
        centered_ = projected.colwise() - line_mean;
        line_cov_.setZero();
        line_cov_.selfadjointView<Eigen::Lower>().rankUpdate(centered_, 1.0 / (pixels - 1));
        constexpr double ridge = 1e-5;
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
        if (factor_.info() != Eigen::Success) throw std::domain_error("Pipeline Cholesky failed");
        centered_ = projected.colwise() - mean_;
        factor_.matrixL().solveInPlace(centered_);
        Eigen::Map<Eigen::RowVectorXd> scores{output, pixels};
        scores = centered_.colwise().norm();
        if (config_.normalise_md) {
            scores.array() -= scores.mean();
            scores /= std::sqrt(scores.squaredNorm() / pixels);
        }
        return true;
    }

public:
    // 每个流独占两个投影缓冲区，输入与输出由调用方持有。
    PixelPipeline(ErxConfig config, std::span<const double> weights) : config_(config) {
        if (config.bands != 108 || config.pixels < 2 || config.projection_dims != 20 ||
            !std::ranges::equal(weights, AotPixelD20::weights))
            throw std::invalid_argument("Expected 108-band D20 seed 23 scan");
        for (auto& slot : slots_) slot.line.resize(20, config.pixels);
        centered_.resize(20, config.pixels);
    }

    // 同步处理一批连续行并排空，可连续调用。回调分别标记提交、开始投影、评分完成。
    // 前两者由生产者调用，最后一个由消费者调用。异常会终止本批，需丢弃该检测器。
    template<class Submit, class Start, class Finish>
    void run(std::span<const double> input, std::span<double> output,
             Submit submit, Start start, Finish finish) {
        const auto pixels = config_.pixels;
        const auto stride = pixels * 108;
        const auto count = input.size() / stride;
        if (input.size() % stride || output.size() != count * pixels)
            throw std::invalid_argument("Incomplete pipeline batch");
        if (!count) return;

        std::atomic<bool> cancelled{false};
        std::exception_ptr errors[2];
        // 短等待以内存轮询为主，长等待主动让出 CPU。对端出错时也能退出。
        const auto wait = [&](Slot& slot, bool ready) {
            for (unsigned spins = 1; slot.ready.load(std::memory_order_acquire) != ready; ++spins) {
                if (cancelled.load(std::memory_order_relaxed)) return false;
                if (spins % 4096 == 0) std::this_thread::yield();
            }
            return true;
        };

        #pragma omp parallel num_threads(2)
        {
            const int id = omp_get_thread_num();
            try {
                if (omp_get_num_threads() != 2)
                    throw std::runtime_error("PixelPipeline requires two OpenMP threads");
                for (std::size_t i = 0; i < count; ++i) {
                    auto& slot = slots_[i % 2];
                    if (id == 1) {
                        submit(i);
                        if (!wait(slot, false)) break;
                        start(i);
                        AotPixelD20::apply(input.data() + stride * i, slot.line.data(), pixels);
                        slot.ready.store(true, std::memory_order_release);
                    } else {
                        if (!wait(slot, true)) break;
                        const bool ready = consume(slot.line, output.data() + pixels * i);
                        finish(i, ready);
                        slot.ready.store(false, std::memory_order_release);
                    }
                }
            } catch (...) {
                errors[id] = std::current_exception();
                cancelled.store(true, std::memory_order_relaxed);
            }
        }
        for (auto error : errors)
            if (error) std::rethrow_exception(error);
    }
};
} // namespace hyperad::detail
