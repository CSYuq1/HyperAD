// D20 融合中心化与 SIMD 评分的等分线程实验。两个线程组跨行重叠，组内按连续像素分区。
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
struct FusedTeam {
    int producers, scorers;
};
inline constexpr std::array<FusedTeam, 10> fused_teams{{
    {4,1}, {5,1}, {4,2}, {6,1}, {5,2}, {4,3}, {7,1}, {6,2}, {5,3}, {4,4}
}};

// prepared 在生产组表示投影完成，在评分组表示转置与中心化完成。
enum class FusedEvent { wait, active, prepared, stats, updated, factored, solve, solved, done, joined, finish, count };

class FusedPipeline {
    using Line = Eigen::Matrix<double, 20, Eigen::Dynamic>;
    using Rows = Eigen::Matrix<double, 20, Eigen::Dynamic, Eigen::RowMajor>;
    using Mean = Eigen::Matrix<double, 20, 1>;
    using Cov = Eigen::Matrix<double, 20, 20>;
    using Event = FusedEvent;
    struct Moments {
        Mean mean;
        Cov cov;
    };
    struct Slot {
        Line line;
        std::array<Moments, 7> parts;
    };
    // 单写者递增序号，分别发布本批已完成的行数，避免标志重用或跨行误读。
    struct alignas(64) Signal {
        std::atomic<std::size_t> value{0};
    };
    struct Group {
        Signal start;
        std::array<Signal, 7> done;
    };

    ErxConfig config_;
    FusedTeam team_;
    std::size_t seen_ = 0;
    std::array<Slot, 2> slots_;
    std::array<Line, 7> scratch_;
    std::array<Rows, 4> white_;
    Moments background_, row_;
    Eigen::LLT<Cov> factor_;

    // 一个方块只读一次投影结果，转置后每个向量的各 lane 对应相邻像素。
    template<int N>
    void tile(const Eigen::Ref<const Line>& line, Rows& rows, Eigen::Index d, Eigen::Index p) const {
        Eigen::Matrix<double, N, N> block = line.block<N, N>(d, p);
        block.transposeInPlace();
        for (int k = 0; k < N; ++k)
            rows.row(d+k).segment<N>(p).array() = block.col(k).transpose().array() - background_.mean[d+k];
    }

    // 20 维分成 8+8+4。末尾不足 4 个像素直接写入行主序工作区。
    void center_transpose(const Eigen::Ref<const Line>& line, Rows& rows) const {
        Eigen::Index p = 0;
        for (; p+8 <= line.cols(); p+=8) {
            tile<8>(line, rows, 0, p);
            tile<8>(line, rows, 8, p);
            tile<4>(line, rows, 16, p);
            tile<4>(line, rows, 16, p+4);
        }
        if (p+4 <= line.cols()) {
            for (int d = 0; d < 20; d+=4) tile<4>(line, rows, d, p);
            p += 4;
        }
        for (; p < line.cols(); ++p)
            rows.col(p) = line.col(p) - background_.mean;
    }

    // 各生产线程保存未归一化的局部离差积。
    static void statistics(const auto& x, Line& tmp, Moments& m) {
        m.mean = x.rowwise().mean();
        tmp = x.colwise() - m.mean;
        m.cov.setZero();
        m.cov.selfadjointView<Eigen::Lower>().rankUpdate(tmp, 1.);
    }

    // 加回各分块均值相对整行均值的偏移项，按固定块序合并。
    void summarize(const Slot& slot) {
        const auto n = config_.pixels;
        const auto size = [&](int j) {
            return n * (j+1) / team_.producers - n * j / team_.producers;
        };
        row_.mean.setZero();
        for (int j = 0; j < team_.producers; ++j)
            row_.mean += slot.parts[j].mean * double(size(j));
        row_.mean /= double(n);
        row_.cov.setZero();
        for (int j = 0; j < team_.producers; ++j) {
            const auto& part = slot.parts[j];
            row_.cov += part.cov;
            const Mean delta = part.mean - row_.mean;
            row_.cov.selfadjointView<Eigen::Lower>().rankUpdate(delta, double(size(j)));
        }
        row_.cov /= double(n - 1);
    }

    // 只有评分组长更新流状态，每行恰好一次。
    void update() {
        row_.cov.diagonal().array() += 1e-5;
        if (seen_++ == 0) background_ = row_;
        else {
            background_.mean -= (background_.mean - row_.mean) * config_.momentum;
            background_.cov -= (background_.cov - row_.cov) * config_.momentum;
        }
    }

    // 分解一次，整组只读共享分解结果。
    void factorize() {
        row_.cov = background_.cov;
        row_.cov.diagonal().array() += 1e-5;
        factor_.compute(row_.cov);
        if (factor_.info() != Eigen::Success) throw std::domain_error("Fused Cholesky failed");
    }

public:
    // 所有行工作区在回放前分配。限于十种组合，避免空分块。
    FusedPipeline(ErxConfig config, std::span<const double> weights, FusedTeam team)
        : config_(config), team_(team) {
        const auto n = config.pixels;
        if (config.bands != 108 || config.projection_dims != 20 || n < 2 ||
            n > std::numeric_limits<std::size_t>::max() / 108 ||
            !std::ranges::equal(weights, AotPixelD20::weights))
            throw std::invalid_argument("Expected D20 seed 23");
        if (!std::ranges::any_of(fused_teams, [team](FusedTeam t) {
                return t.producers == team.producers && t.scorers == team.scorers;
            }) ||
            n < static_cast<std::size_t>(std::max(team.producers, team.scorers)))
            throw std::invalid_argument("Invalid hybrid team");
        for (auto& slot : slots_) slot.line.resize(20, n);
        for (int j = 0; j < team.producers; ++j)
            scratch_[j].resize(20, n*(j+1)/team.producers - n*j/team.producers);
        for (int j = 0; j < team.scorers; ++j)
            white_[j].resize(20, n*(j+1)/team.scorers - n*j/team.scorers);
    }

    // 同步排空一批，返回有效行数。异常后停止两组并丢弃本检测器。
    template<class Observer>
    std::size_t run(std::span<const double> input, std::span<double> output, Observer observe) {
        const auto n = config_.pixels;
        const auto count = input.size() / (108*n);
        if (input.size() % (108*n) || output.size() != count*n)
            throw std::invalid_argument("Incomplete hybrid batch");
        if (!count) return 0;
        const auto warm = std::min(count, config_.buffer_len > seen_ + 1 ? config_.buffer_len - seen_ - 1 : 0);
        const int total = team_.producers + team_.scorers;
        Group producers, scorers;
        Signal published, released;
        std::atomic<bool> stop{false};
        std::array<std::exception_ptr, 8> errors{};
        const auto wait = [&](Signal& s, std::size_t value) {
            for (unsigned k = 1; s.value.load(std::memory_order_acquire) < value; ++k) {
                if (stop.load(std::memory_order_relaxed)) return false;
                if (k % 4096 == 0) std::this_thread::yield();
            }
            return true;
        };

        #pragma omp parallel num_threads(total)
        {
            const int id = omp_get_thread_num();
            try {
                if (omp_get_num_threads() != total) throw std::runtime_error("Insufficient OpenMP team");
                const bool producer = id >= team_.scorers;
                const int rank = producer ? id - team_.scorers : id;
                const int size = producer ? team_.producers : team_.scorers;
                Group& group = producer ? producers : scorers;
                const auto first = n*rank/size;
                const auto length = n*(rank+1)/size - first;
                // 辅助评分线程只参与有效行，预热行不需要求解。
                for (std::size_t i = (!producer && rank) ? warm : 0; i < count; ++i) {
                    const auto mark = [&](Event event) { observe(i, id, event); };
                    auto& slot = slots_[i % 2];
                    double* scores = output.data() + n*i;
                    mark(Event::wait);
                    if (rank) {
                        if (!wait(group.start, i+1)) break;
                        mark(Event::active);
                    } else if (producer) {
                        if (i >= 2 && !wait(released, i-1)) break;
                        mark(Event::active);
                        if (size > 1) group.start.value.store(i+1, std::memory_order_release);
                    } else {
                        if (!wait(published, i+1)) break;
                        mark(Event::active);
                        summarize(slot);
                        mark(Event::stats);
                        update();
                        mark(Event::updated);
                        if (i < warm) {
                            released.value.store(i+1, std::memory_order_release);
                            continue;
                        }
                        factorize();
                        mark(Event::factored);
                        if (size > 1) group.start.value.store(i+1, std::memory_order_release);
                    }

                    if (producer) {
                        AotPixelD20::apply(input.data() + (n*i+first)*108, slot.line.data() + first*20, length);
                        mark(Event::prepared);
                        statistics(slot.line.middleCols(first, length), scratch_[rank], slot.parts[rank]);
                    } else {
                        mark(Event::solve);
                        auto& x = white_[rank];
                        center_transpose(slot.line.middleCols(first, length), x);
                        mark(Event::prepared);
                        factor_.matrixL().solveInPlace(x);
                        mark(Event::solved);
                        Eigen::Map<Eigen::RowVectorXd>(scores + first, length) = x.colwise().norm();
                    }
                    mark(Event::done);
                    if (rank) {
                        group.done[rank].value.store(i+1, std::memory_order_release);
                        continue;
                    }
                    for (int j = 1; j < size; ++j)
                        if (!wait(group.done[j], i+1)) break;
                    if (stop.load(std::memory_order_relaxed)) break;
                    mark(Event::joined);
                    if (!producer && config_.normalise_md) {
                        Eigen::Map<Eigen::RowVectorXd> y{scores, static_cast<Eigen::Index>(n)};
                        y.array() -= y.mean();
                        y /= std::sqrt(y.squaredNorm() / n);
                    }
                    mark(Event::finish);
                    (producer ? published : released).value.store(i+1, std::memory_order_release);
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
