// 融合 D20 预取实验。保持等分、双槽和评分顺序，五个预取位置互斥。
#pragma once

#include "aot_d20.hpp"
#include "hyperad/erx/pipeline/fused_pipeline.hpp"
#include <cstdint>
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
// 距离单位由策略决定。A 按行，B/D/E 按覆盖的像素数，C 按像素前瞻距离。
enum class Prefetch { off, whole, prefix, rolling, staggered, projected };
struct PrefetchPlan {
    Prefetch strategy;
    std::size_t distance;
};

// prepared 在生产组表示投影完成，在评分组表示转置与中心化完成。
enum class PrefetchEvent { wait, active, prepared, stats, updated, factored, solve, solved, done, joined, finish, queued, issuing, issued, count };

class PrefetchPipeline {
    using Line = Eigen::Matrix<double, 20, Eigen::Dynamic>;
    using Rows = Eigen::Matrix<double, 20, Eigen::Dynamic, Eigen::RowMajor>;
    using Mean = Eigen::Matrix<double, 20, 1>;
    using Cov = Eigen::Matrix<double, 20, 20>;
    using Event = PrefetchEvent;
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
    PrefetchPlan plan_;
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

    // 首尾只提示区间内的地址，处理中间跨过的每个 64 字节缓存行。
    static void hint(const double* data, std::size_t values) {
        constexpr auto step = 64/sizeof(double);
        __builtin_prefetch(data, 0, 2);
        const auto offset = reinterpret_cast<std::uintptr_t>(data) % 64 / sizeof(double);
        for (std::size_t k = step-offset; k < values; k += step)
            __builtin_prefetch(data+k, 0, 2);
    }

    // C 仅前瞻当前线程的本行分块，尾部继续执行原 AOT。
    void project(const double* src, double* dst, std::size_t length) const {
        std::size_t j = 0;
        if (plan_.strategy == Prefetch::rolling && plan_.distance < length) {
            for (; j < length-plan_.distance; ++j) {
                hint(src+(j+plan_.distance)*108, 108);
                AotPixelD20::pixel(src+j*108, dst+j*20);
            }
        }
        AotPixelD20::apply(src+j*108, dst+j*20, length-j);
    }

public:
    // 使用与原融合版相同的工作区与输入校验。
    PrefetchPipeline(ErxConfig config, std::span<const double> weights, FusedTeam team, PrefetchPlan plan)
        : config_(config), team_(team), plan_(plan) {
        if ((plan.strategy == Prefetch::off) != (plan.distance == 0))
            throw std::invalid_argument("Invalid prefetch distance");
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
        std::array<Signal, 7> wave;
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
                        // E 只在生产者发布后，由 S0 在合并和分解前请求投影结果。
                        if (plan_.strategy == Prefetch::projected && i >= warm) {
                            mark(Event::issuing);
                            hint(slot.line.data(), 20*std::min(n, plan_.distance));
                            mark(Event::issued);
                        }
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
                        const auto* src = input.data() + (n*i+first)*108;
                        const auto prefix = std::min(length, plan_.distance)*108;
                        // D 两条独立令牌链，前一个线程发完预取才启动链中下一个。
                        if (plan_.strategy == Prefetch::staggered) {
                            mark(Event::queued);
                            if (rank >= 2 && !wait(wave[rank-2], i+1)) break;
                            mark(Event::issuing);
                            hint(src, prefix);
                            wave[rank].value.store(i+1, std::memory_order_release);
                            mark(Event::issued);
                        }
                        project(src, slot.line.data() + first*20, length);
                        mark(Event::prepared);
                        // B 将下一行的前缀读取与本行统计重叠。
                        if (plan_.strategy == Prefetch::prefix && i+1 < count) {
                            mark(Event::issuing);
                            hint(src+n*108, prefix);
                            mark(Event::issued);
                        }
                        statistics(slot.line.middleCols(first, length), scratch_[rank], slot.parts[rank]);
                        // A 统计完成后请求未来一整行，各线程只请求自己的区间。
                        if (plan_.strategy == Prefetch::whole && plan_.distance < count-i) {
                            mark(Event::issuing);
                            hint(src+plan_.distance*n*108, length*108);
                            mark(Event::issued);
                        }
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
