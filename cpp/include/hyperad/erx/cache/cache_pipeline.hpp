// D20 缓存实验。共用分块、统计和评分，支持跨行流水线与八核同组回放。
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
struct HotTeam {
    int producers, scorers;
};
inline constexpr std::array<HotTeam, 11> hot_teams{
    {{6, 2}, {5, 3}, {4, 4}, {8, 1}, {8, 2}, {8, 3}, {8, 4}, {8, 5}, {8, 6}, {8, 7}, {8, 8}}};

// prepared 在生产组表示投影完成，在评分组表示转置与中心化完成。
enum class HotEvent {
    wait,
    active,
    prepared,
    stats,
    updated,
    factored,
    solve,
    solved,
    done,
    joined,
    finish,
    centered,
    scored,
    gathered,
    count
};

class HotPipeline {
    using Line = Eigen::Matrix<double, 20, Eigen::Dynamic>;
    using Rows = Eigen::Matrix<double, 20, Eigen::Dynamic, Eigen::RowMajor>;
    using Mean = Eigen::Matrix<double, 20, 1>;
    using Cov = Eigen::Matrix<double, 20, 20>;
    using Event = HotEvent;
    struct Moments {
        Mean mean;
        Cov cov;
    };
    struct Slot {
        Line line;
        std::array<Moments, 8> parts;
    };
    // 单写者递增序号，分别发布本批已完成的行数，避免标志重用或跨行误读。
    struct alignas(64) Signal {
        std::atomic<std::size_t> value{0};
    };
    struct Group {
        Signal start;
        std::array<Signal, 8> done;
    };

    ErxConfig config_;
    HotTeam team_;
    std::size_t seen_ = 0;
    std::array<Slot, 2> slots_;
    std::array<Line, 8> scratch_;
    std::array<Rows, 8> white_;
    Moments background_, row_;
    Eigen::LLT<Cov> factor_;

    // 一个方块只读一次投影结果，转置后每个向量的各 lane 对应相邻像素。
    template <int N>
    void tile(const Eigen::Ref<const Line> &line, Rows &rows, Eigen::Index d, Eigen::Index p) const;
    void center_transpose(const Eigen::Ref<const Line> &line, Rows &rows) const;

    // 各生产线程保存未归一化的局部离差积。
    static void statistics(const auto &x, Line &tmp, Moments &m) {
        m.mean = x.rowwise().mean();
        tmp = x.colwise() - m.mean;
        m.cov.setZero();
        m.cov.selfadjointView<Eigen::Lower>().rankUpdate(tmp, 1.);
    }

    // 加回各分块均值相对整行均值的偏移项，按固定块序合并。
    void summarize(const Slot &slot);

    // 只有评分组长更新流状态，每行恰好一次。
    void update();

    // 分解一次，整组只读共享分解结果。
    void factorize();

  public:
    // 所有行工作区在回放前分配。限于已测试组合，避免空分块。
    HotPipeline(ErxConfig config, std::span<const double> weights, HotTeam team);

    // 八核组内同步。shift 为 0 时本核评分，为 1 时轮换相邻分块。
    template <class Observer>
    std::size_t owned(std::span<const double> input, std::span<double> output, Observer observe,
                      std::size_t window, int shift) {
        if (team_.producers != 8 || team_.scorers != 8 || (shift != 0 && shift != 1))
            throw std::invalid_argument("Owner requires eight blocks and shift 0 or 1");
        const auto n = config_.pixels;
        const auto count = input.size() / (108 * n);
        if (input.size() % (108 * n) || output.size() != count * n)
            throw std::invalid_argument("Incomplete hybrid batch");
        if (!count)
            return 0;
        if (!window || window > count)
            throw std::invalid_argument("window");
        const auto warm = std::min(count, config_.buffer_len > seen_ + 1 ? config_.buffer_len - seen_ - 1 : 0);
        const int total = 8;
        Group producers, scorers;
        Signal published, released;
        std::atomic<bool> stop{false};
        std::array<std::exception_ptr, 8> errors{};
        const auto wait = [&](Signal &s, std::size_t value) {
            for (unsigned k = 1; s.value.load(std::memory_order_acquire) < value; ++k) {
                if (stop.load(std::memory_order_relaxed))
                    return false;
                if (k % 4096 == 0)
                    std::this_thread::yield();
            }
            return true;
        };

        // 同一组线程依次投影、等待公共因子、评分、等待归一化。
#pragma omp parallel num_threads(total)
        {
            const int id = omp_get_thread_num();
            try {
                if (omp_get_num_threads() != total)
                    throw std::runtime_error("Insufficient team");
                const auto first = n * id / 8, length = n * (id + 1) / 8 - first;
                const int block = (id + shift) % 8;
                const auto x0 = n * block / 8, width = n * (block + 1) / 8 - x0;
                for (std::size_t i = 0; i < count; ++i) {
                    auto mark = [&](Event e) { observe(i, id, e); };
                    auto &slot = slots_[0];
                    mark(Event::wait);
                    if (id && !wait(released, i))
                        break;
                    mark(Event::active);
                    AotPixelD20::apply(input.data() + (n * (i % window) + first) * 108,
                                       slot.line.data() + first * 20, length);
                    mark(Event::prepared);
                    statistics(slot.line.middleCols(first, length), scratch_[id], slot.parts[id]);
                    mark(Event::done);
                    if (id) {
                        producers.done[id].value.store(i + 1, std::memory_order_release);
                        if (!wait(published, i + 1))
                            break;
                    } else {
                        for (int j = 1; j < total; ++j)
                            if (!wait(producers.done[j], i + 1))
                                break;
                        if (stop.load())
                            break;
                        mark(Event::joined);
                        summarize(slot);
                        mark(Event::stats);
                        update();
                        mark(Event::updated);
                        if (i >= warm)
                            factorize();
                        mark(Event::factored);
                        published.value.store(i + 1, std::memory_order_release);
                    }
                    if (i >= warm) {
                        mark(Event::solve);
                        auto &x = white_[block];
                        center_transpose(slot.line.middleCols(x0, width), x);
                        mark(Event::centered);
                        factor_.matrixL().solveInPlace(x);
                        mark(Event::solved);
                        auto *scores = output.data() + i * n;
                        Eigen::Map<Eigen::RowVectorXd>(scores + x0, width) = x.colwise().norm();
                        mark(Event::scored);
                        if (id)
                            scorers.done[id].value.store(i + 1, std::memory_order_release);
                        else {
                            for (int j = 1; j < total; ++j)
                                if (!wait(scorers.done[j], i + 1))
                                    break;
                            if (stop.load())
                                break;
                            mark(Event::gathered);
                            if (config_.normalise_md) {
                                Eigen::Map<Eigen::RowVectorXd> y{scores, static_cast<Eigen::Index>(n)};
                                y.array() -= y.mean();
                                y /= std::sqrt(y.squaredNorm() / n);
                            }
                        }
                    }
                    mark(Event::finish);
                    if (!id)
                        released.value.store(i + 1, std::memory_order_release);
                }
            } catch (...) {
                errors[id] = std::current_exception();
                stop.store(true);
            }
        }
        for (auto error : errors)
            if (error)
                std::rethrow_exception(error);
        return count - warm;
    }

    // window 指定循环读取的行数。同步排空一批，返回有效行数。异常后停止两组并丢弃本检测器。
    template <class Observer>
    std::size_t run(std::span<const double> input, std::span<double> output, Observer observe,
                    std::size_t window) {
        const auto n = config_.pixels;
        const auto count = input.size() / (108 * n);
        if (input.size() % (108 * n) || output.size() != count * n)
            throw std::invalid_argument("Incomplete hybrid batch");
        if (!count)
            return 0;
        if (!window || window > count)
            throw std::invalid_argument("window");
        const auto warm = std::min(count, config_.buffer_len > seen_ + 1 ? config_.buffer_len - seen_ - 1 : 0);
        const int total = team_.producers + team_.scorers;
        Group producers, scorers;
        Signal published, released;
        std::atomic<bool> stop{false};
        std::array<std::exception_ptr, 16> errors{};
        const auto wait = [&](Signal &s, std::size_t value) {
            for (unsigned k = 1; s.value.load(std::memory_order_acquire) < value; ++k) {
                if (stop.load(std::memory_order_relaxed))
                    return false;
                if (k % 4096 == 0)
                    std::this_thread::yield();
            }
            return true;
        };

#pragma omp parallel num_threads(total)
        {
            const int id = omp_get_thread_num();
            try {
                if (omp_get_num_threads() != total)
                    throw std::runtime_error("Insufficient OpenMP team");
                const bool producer = id >= team_.scorers;
                const int rank = producer ? id - team_.scorers : id;
                const int size = producer ? team_.producers : team_.scorers;
                Group &group = producer ? producers : scorers;
                const auto first = n * rank / size;
                const auto length = n * (rank + 1) / size - first;
                // 辅助评分线程只参与有效行，预热行不需要求解。
                for (std::size_t i = (!producer && rank) ? warm : 0; i < count; ++i) {
                    const auto mark = [&](Event event) { observe(i, id, event); };
                    auto &slot = slots_[i % 2];
                    double *scores = output.data() + n * i;
                    mark(Event::wait);
                    if (rank) {
                        if (!wait(group.start, i + 1))
                            break;
                        mark(Event::active);
                    } else if (producer) {
                        if (i >= 2 && !wait(released, i - 1))
                            break;
                        mark(Event::active);
                        if (size > 1)
                            group.start.value.store(i + 1, std::memory_order_release);
                    } else {
                        if (!wait(published, i + 1))
                            break;
                        mark(Event::active);
                        summarize(slot);
                        mark(Event::stats);
                        update();
                        mark(Event::updated);
                        if (i < warm) {
                            released.value.store(i + 1, std::memory_order_release);
                            continue;
                        }
                        factorize();
                        mark(Event::factored);
                        if (size > 1)
                            group.start.value.store(i + 1, std::memory_order_release);
                    }

                    if (producer) {
                        AotPixelD20::apply(input.data() + (n * (i % window) + first) * 108,
                                           slot.line.data() + first * 20, length);
                        mark(Event::prepared);
                        statistics(slot.line.middleCols(first, length), scratch_[rank], slot.parts[rank]);
                    } else {
                        mark(Event::solve);
                        auto &x = white_[rank];
                        center_transpose(slot.line.middleCols(first, length), x);
                        mark(Event::prepared);
                        factor_.matrixL().solveInPlace(x);
                        mark(Event::solved);
                        Eigen::Map<Eigen::RowVectorXd>(scores + first, length) = x.colwise().norm();
                    }
                    mark(Event::done);
                    if (rank) {
                        group.done[rank].value.store(i + 1, std::memory_order_release);
                        continue;
                    }
                    for (int j = 1; j < size; ++j)
                        if (!wait(group.done[j], i + 1))
                            break;
                    if (stop.load(std::memory_order_relaxed))
                        break;
                    mark(Event::joined);
                    if (!producer && config_.normalise_md) {
                        Eigen::Map<Eigen::RowVectorXd> y{scores, static_cast<Eigen::Index>(n)};
                        y.array() -= y.mean();
                        y /= std::sqrt(y.squaredNorm() / n);
                    }
                    mark(Event::finish);
                    (producer ? published : released).value.store(i + 1, std::memory_order_release);
                }
            } catch (...) {
                errors[id] = std::current_exception();
                stop.store(true, std::memory_order_relaxed);
            }
        }
        for (auto error : errors)
            if (error)
                std::rethrow_exception(error);
        return count - warm;
    }
};
} // namespace hyperad::detail
