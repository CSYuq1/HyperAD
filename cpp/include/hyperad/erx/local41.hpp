// Local 4+1 独立实验。控制组、评分侧融合与生产侧加权分区共享同一双缓冲协议。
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
#include <limits>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <thread>

namespace hyperad::detail {
enum class LocalMode { control, fused, balanced };
// prepared 在生产者表示投影完成，在评分者表示中心化完成。
enum class LocalEvent { wait, active, prepared, stats, updated, factored, solve, solved, done, joined, finish, count };

class Local41 {
    using Line = Eigen::Matrix<double, 20, Eigen::Dynamic>;
    using Rows = Eigen::Matrix<double, 20, Eigen::Dynamic, Eigen::RowMajor>;
    using Mean = Eigen::Matrix<double, 20, 1>;
    using Cov = Eigen::Matrix<double, 20, 20>;
    using Event = LocalEvent;
    struct Moments {
        Mean mean;
        Cov cov;
    };
    struct Slot {
        Line line;
        std::array<Moments, 4> parts;
    };
    struct alignas(64) Signal {
        std::atomic<std::size_t> value{0};
    };

    ErxConfig config_;
    LocalMode mode_;
    std::array<std::size_t, 5> cuts_;
    std::size_t seen_ = 0;
    std::array<Slot, 2> slots_;
    std::array<Line, 4> scratch_;
    Line white_;
    Rows rows_;
    Moments background_, row_;
    Eigen::LLT<Cov> factor_;

    // 一个方块只读一次投影结果，转置后每个向量的各 lane 对应相邻像素。
    template<int N>
    void tile(const Line& line, Eigen::Index d, Eigen::Index p) {
        Eigen::Matrix<double, N, N> block = line.block<N, N>(d, p);
        block.transposeInPlace();
        for (int k = 0; k < N; ++k)
            rows_.row(d+k).segment<N>(p).array() = block.col(k).transpose().array() - background_.mean[d+k];
    }

    // 20 维分成 8+8+4。末尾不足 4 个像素直接写入行主序工作区。
    void center_transpose(const Line& line) {
        Eigen::Index p = 0;
        for (; p+8 <= line.cols(); p+=8) {
            tile<8>(line, 0, p);
            tile<8>(line, 8, p);
            tile<4>(line, 16, p);
            tile<4>(line, 16, p+4);
        }
        if (p+4 <= line.cols()) {
            for (int d = 0; d < 20; d+=4) tile<4>(line, d, p);
            p += 4;
        }
        for (; p < line.cols(); ++p)
            rows_.col(p) = line.col(p) - background_.mean;
    }

    // 按实际块长合并局部统计，保持 Local 的固定归约顺序与样本协方差定义。
    void summarize(const Slot& slot) {
        row_.mean.setZero();
        for (int j = 0; j < 4; ++j)
            row_.mean += slot.parts[j].mean * double(cuts_[j+1] - cuts_[j]);
        row_.mean /= double(config_.pixels);
        row_.cov.setZero();
        for (int j = 0; j < 4; ++j) {
            const auto& part = slot.parts[j];
            row_.cov += part.cov;
            const Mean delta = part.mean - row_.mean;
            row_.cov.selfadjointView<Eigen::Lower>().rankUpdate(delta, double(cuts_[j+1] - cuts_[j]));
        }
        row_.cov /= double(config_.pixels - 1);
    }

    // 每行由 S0 唯一更新背景，包括尚不出分的预热行。
    void update() {
        row_.cov.diagonal().array() += 1e-5;
        if (seen_++ == 0) background_ = row_;
        else {
            background_.mean -= (background_.mean - row_.mean) * config_.momentum;
            background_.cov -= (background_.cov - row_.cov) * config_.momentum;
        }
    }

    // 只改变 RHS 的存储顺序，沿用同一分解结果和 Eigen 范数。
    template<class Matrix, class Mark>
    void score(Matrix& x, double* scores, Mark mark) {
        mark(Event::prepared);
        factor_.matrixL().solveInPlace(x);
        mark(Event::solved);
        Eigen::Map<Eigen::RowVectorXd>(scores, x.cols()) = x.colwise().norm();
    }

public:
    // 将原先较早完成的 P0 加权，边界尽量取偶数，避免两个像素共享的缓存行跨线程。
    static std::array<std::size_t, 5> partition(std::size_t n, LocalMode mode) {
        if (n < 4 || n > std::numeric_limits<std::size_t>::max()/108)
            throw std::invalid_argument("Local 4+1 needs at least four pixels and a valid line stride");
        if (mode != LocalMode::balanced || n < 32)
            return {0, n/4, n/2, n*3/4, n};
        // Beach 标定的助手份额约为 24.5%，各自取最近偶数，P0 接收剩余像素。
        const auto helper = 2*((n*49 + 200)/400);
        return {0, n-3*helper, n-2*helper, n-helper, n};
    }

    // 分块固定在回放前，热路径无需计时反馈或额外调度。
    Local41(ErxConfig config, std::span<const double> weights, LocalMode mode)
        : config_(config), mode_(mode), cuts_(partition(config.pixels, mode)) {
        if (config.bands != 108 || config.projection_dims != 20 ||
            !std::ranges::equal(weights, AotPixelD20::weights))
            throw std::invalid_argument("Expected D20 seed 23");
        for (auto& slot : slots_) slot.line.resize(20, config.pixels);
        for (int j = 0; j < 4; ++j) scratch_[j].resize(20, cuts_[j+1]-cuts_[j]);
        if (mode == LocalMode::fused) rows_.resize(20, config.pixels);
        else white_.resize(20, config.pixels);
    }

    // 按批同步排空，槽 i 在 S0 释放 i-2 之后才能写入。出错后调用方丢弃实例。
    template<class Observer>
    std::size_t run(std::span<const double> input, std::span<double> output, Observer observe) {
        const auto n = config_.pixels;
        const auto count = input.size() / (108*n);
        if (input.size() % (108*n) || output.size() != count*n)
            throw std::invalid_argument("Incomplete Local 4+1 batch");
        if (!count) return 0;
        const auto warm = std::min(count, config_.buffer_len > seen_ + 1 ? config_.buffer_len - seen_ - 1 : 0);
        Signal start, published, released;
        std::array<Signal, 4> done;
        std::atomic<bool> stop{false};
        std::array<std::exception_ptr, 5> errors{};
        const auto wait = [&](Signal& s, std::size_t value) {
            for (unsigned k = 1; s.value.load(std::memory_order_acquire) < value; ++k) {
                if (stop.load(std::memory_order_relaxed)) return false;
                if (k % 4096 == 0) std::this_thread::yield();
            }
            return true;
        };

        #pragma omp parallel num_threads(5)
        {
            const int id = omp_get_thread_num();
            try {
                if (omp_get_num_threads() != 5) throw std::runtime_error("Insufficient OpenMP team");
                for (std::size_t i = 0; i < count; ++i) {
                    auto& slot = slots_[i % 2];
                    const auto mark = [&](Event e) { observe(i, id, e); };
                    mark(Event::wait);
                    if (id != 0) {
                        const int rank = id-1;
                        if (rank) {
                            if (!wait(start, i+1)) break;
                        } else if (i >= 2 && !wait(released, i-1)) break;
                        mark(Event::active);
                        if (!rank) start.value.store(i+1, std::memory_order_release);
                        const auto first = cuts_[rank];
                        const auto length = cuts_[rank+1] - first;
                        AotPixelD20::apply(input.data() + (n*i+first)*108, slot.line.data() + first*20, length);
                        mark(Event::prepared);
                        const auto x = slot.line.middleCols(first, length);
                        auto& m = slot.parts[rank];
                        auto& tmp = scratch_[rank];
                        m.mean = x.rowwise().mean();
                        tmp = x.colwise() - m.mean;
                        m.cov.setZero();
                        m.cov.selfadjointView<Eigen::Lower>().rankUpdate(tmp, 1.);
                        mark(Event::done);
                        if (rank) {
                            done[rank].value.store(i+1, std::memory_order_release);
                            continue;
                        }
                        for (int j = 1; j < 4; ++j)
                            if (!wait(done[j], i+1)) break;
                        if (stop.load(std::memory_order_relaxed)) break;
                        mark(Event::joined);
                        mark(Event::finish);
                        published.value.store(i+1, std::memory_order_release);
                        continue;
                    }

                    if (!wait(published, i+1)) break;
                    mark(Event::active);
                    summarize(slot);
                    mark(Event::stats);
                    update();
                    mark(Event::updated);
                    if (i >= warm) {
                        row_.cov = background_.cov;
                        row_.cov.diagonal().array() += 1e-5;
                        factor_.compute(row_.cov);
                        if (factor_.info() != Eigen::Success) throw std::domain_error("Local Cholesky failed");
                        mark(Event::factored);
                        double* scores = output.data() + i*n;
                        mark(Event::solve);
                        if (mode_ == LocalMode::fused) {
                            center_transpose(slot.line);
                            score(rows_, scores, mark);
                        } else {
                            white_ = slot.line.colwise() - background_.mean;
                            score(white_, scores, mark);
                        }
                        mark(Event::done);
                        mark(Event::joined);
                        if (config_.normalise_md) {
                            Eigen::Map<Eigen::RowVectorXd> y{scores, static_cast<Eigen::Index>(n)};
                            y.array() -= y.mean();
                            y /= std::sqrt(y.squaredNorm() / n);
                        }
                        mark(Event::finish);
                    }
                    released.value.store(i+1, std::memory_order_release);
                }
            } catch (...) {
                errors[id] = std::current_exception();
                stop.store(true, std::memory_order_relaxed);
            }
        }
        for (auto error : errors)
            if (error) std::rethrow_exception(error);
        return count - warm;
    }
};
} // namespace hyperad::detail
