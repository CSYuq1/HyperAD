// B16 汇合策略。沿用 EMA 实验私有的 D20 转置、统计和更新公式。
#include "hyperad/erx/scheduling/join.hpp"
#include "aot_d20.hpp"
#include "hyperad/erx/erx_config.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <omp.h>
#include <semaphore>
#include <span>
#include <stdexcept>
#include <thread>

namespace hyperad::detail {

struct JoinStream::State {
    using Line = Eigen::Matrix<double, 20, Eigen::Dynamic>;
    using Rows = Eigen::Matrix<double, 20, Eigen::Dynamic, Eigen::RowMajor>;
    using Mean = Eigen::Matrix<double, 20, 1>;
    using Cov = Eigen::Matrix<double, 20, 20>;
    struct Moments {
        Mean mean;
        Cov cov;
    };

    struct Slot {
        Line line;
        std::array<Moments, 24> parts;
    };

    // 单写者递增序号，分别发布本批已完成的行数，避免标志重用或跨行误读。
    struct alignas(64) Signal {
        std::atomic<std::size_t> value{0};
    };

    struct Group {
        Signal start;
        std::array<Signal, 8> done;
    };

    struct Model {
        Mean mean;
        Eigen::LLT<Cov> factor;
    };
    ErxConfig config_;
    Join policy;
    static constexpr int workers = 6, k = 16;
    bool used = false;
    Slot slots_[4];
    Line scratch_[8];
    Rows white_[8];
    Model models[2];
    Moments row_, background_;
    std::size_t seen_ = 0;
    // 一个方块只读一次投影结果，转置后每个向量的各 lane 对应相邻像素。
    template <int N>
    void tile(const Eigen::Ref<const Line> &line, Rows &rows, const Mean &mean, Eigen::Index d,
              Eigen::Index p) const {
        Eigen::Matrix<double, N, N> block = line.block<N, N>(d, p);
        block.transposeInPlace();
        for (int k = 0; k < N; ++k)
            rows.row(d + k).segment<N>(p).array() = block.col(k).transpose().array() - mean[d + k];
    }

    // 20 维分成 8+8+4。末尾不足 4 个像素直接写入行主序工作区。
    void center_transpose(const Eigen::Ref<const Line> &line, Rows &rows, const Mean &mean) const {
        Eigen::Index p = 0;
        for (; p + 8 <= line.cols(); p += 8) {
            tile<8>(line, rows, mean, 0, p);
            tile<8>(line, rows, mean, 8, p);
            tile<4>(line, rows, mean, 16, p);
            tile<4>(line, rows, mean, 16, p + 4);
        }
        if (p + 4 <= line.cols()) {
            for (int d = 0; d < 20; d += 4)
                tile<4>(line, rows, mean, d, p);
            p += 4;
        }
        for (; p < line.cols(); ++p)
            rows.col(p) = line.col(p) - mean;
    }

    // 各生产线程保存未归一化的局部离差积。
    static void statistics(const auto &x, Line &tmp, Moments &m) {
        m.mean = x.rowwise().mean();
        tmp = x.colwise() - m.mean;
        m.cov.setZero();
        m.cov.selfadjointView<Eigen::Lower>().rankUpdate(tmp, 1.);
    }

    // 加回各分块均值相对整行均值的偏移项，按固定块序合并。
    void summarize(const Slot &slot, int blocks = workers) {
        const auto n = config_.pixels;
        const auto size = [&](int j) { return n * (j + 1) / blocks - n * j / blocks; };
        row_.mean.setZero();
        for (int j = 0; j < blocks; ++j)
            row_.mean += slot.parts[j].mean * double(size(j));
        row_.mean /= double(n);
        row_.cov.setZero();
        for (int j = 0; j < blocks; ++j) {
            const auto &part = slot.parts[j];
            row_.cov += part.cov;
            const Mean delta = part.mean - row_.mean;
            row_.cov.selfadjointView<Eigen::Lower>().rankUpdate(delta, double(size(j)));
        }
        row_.cov /= double(n - 1);
    }

    // 仅更新线程修改 EMA，评分线程只读已发布的快照。
    void update() {
        row_.cov.diagonal().array() += 1e-5;
        if (seen_++ == 0)
            background_ = row_;
        else {
            background_.mean -= (background_.mean - row_.mean) * config_.momentum;
            background_.cov -= (background_.cov - row_.cov) * config_.momentum;
        }
    }

    // 发布前完成快照，在读者仍使用旧分解时不覆盖它。
    void factorize(Model &model) {
        row_.cov = background_.cov;
        row_.cov.diagonal().array() += 1e-5;
        model.mean = background_.mean;
        model.factor.compute(row_.cov);
        if (model.factor.info() != Eigen::Success)
            throw std::domain_error("EMA LLT");
    }

    // 初始化只读历史行，所有策略以相同更新频率启动。
    State(ErxConfig cfg, std::span<const double> weights, std::span<const double> init, Join p)
        : config_(cfg), policy(p) {
        const auto n = cfg.pixels;
        if (n < 24 || n > init.size() / 108 || cfg.bands != 108 || cfg.projection_dims != 20 ||
            cfg.buffer_len < 2 || init.size() % (108 * n) || init.size() / (108 * n) != cfg.buffer_len - 1 ||
            !std::ranges::equal(weights, AotPixelD20::weights))
            throw std::invalid_argument("Expected D20 seed 23, history");
        for (auto &slot : slots_)
            slot.line.resize(20, n);
        for (int j = 0; j < workers; ++j) {
            const auto len = n * (j + 1) / workers - n * j / workers;
            scratch_[j].resize(20, len);
        }

        for (int j = 0; j < 2; ++j)
            white_[j].resize(20, n * (j + 1) / 2 - n * j / 2);
        auto &slot = slots_[0];
        for (size_t i = 0; i < cfg.buffer_len - 1; ++i) {
            AotPixelD20::apply(init.data() + i * n * 108, slot.line.data(), n);
            for (int j = 0; j < workers; ++j) {
                auto first = n * j / workers;
                statistics(slot.line.middleCols(first, n * (j + 1) / workers - first), scratch_[j],
                           slot.parts[j]);
            }
            summarize(slot);
            update();
        }
        factorize(models[0]);
    }

    // A 合并两个相邻子树的样本均值与未归一化离差积。
    void combine(Slot &slot, int left, int step) {
        auto boundary = [&](int j) { return config_.pixels * std::min(j, workers) / workers; };
        const double a = boundary(left + step) - boundary(left);
        const double b = boundary(left + 2 * step) - boundary(left + step);
        auto &x = slot.parts[left];
        const auto &y = slot.parts[left + step];
        const Mean delta = y.mean - x.mean;
        x.cov += y.cov;
        x.cov.selfadjointView<Eigen::Lower>().rankUpdate(delta, a * b / (a + b));
        x.mean += delta * (b / (a + b));
    }

    // 吞吐路径不读时钟。阶段路径以相邻时间戳差累计多段等待和分块计算。
    static long long now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    template <Probe mode>
    void execute(std::span<const double> input, std::span<double> output, std::span<JoinTrace> trace) {
        const auto n = config_.pixels, lines = output.size() / n;
        const bool offload = policy == Join::sleep || policy == Join::spin;
        const bool ring = policy == Join::ring;
        const int total = offload ? 9 : 8;
        if (used || output.size() % n || input.size() / (108 * n) != lines || input.size() % (108 * n) ||
            (mode != Probe::off && trace.size() != lines * total))
            throw std::invalid_argument("Invalid join batch");
        used = true;
        Group producers, scorers;
        Signal published, released, version, arrivals;
        std::array<Signal, workers> claims;
        std::binary_semaphore request{0};
        std::atomic<bool> stop = false;
        std::array<std::exception_ptr, 9> errors{};
        auto check = [&] {
            if (stop.load(std::memory_order_relaxed))
                throw std::runtime_error("join cancelled");
        };
        auto await = [&](Signal &s, size_t seq) {
            for (unsigned j = 1; s.value.load(std::memory_order_acquire) < seq; ++j) {
                check();
                if (j % 4096 == 0)
                    std::this_thread::yield();
            }
        };
        auto publish = [](Signal &s, size_t seq) { s.value.store(seq, std::memory_order_release); };
#pragma omp parallel num_threads(total)
        {
            const int id = omp_get_thread_num();
            try {
                if (omp_get_num_threads() != total)
                    throw std::runtime_error("Incomplete team");
                const bool scorer = id < 2, updater = id == 8;
                const int rank = scorer ? id : id - 2;
                const int size = scorer ? 2 : workers;
                const auto first = n * rank / size, len = n * (rank + 1) / size - first;
                auto &group = scorer ? scorers : producers;
                for (size_t i = 0; i < lines; i += updater ? k : 1) {
                    const bool refresh = i % k == 0;
                    const auto prior = (i + k - 1) / k;
                    auto &slot = slots_[i % (ring ? 4 : 2)];
                    JoinTrace dummy;
                    auto &t = mode == Probe::off ? dummy : trace[id * lines + i];
                    long long last = 0;
                    if constexpr (mode == Probe::stages)
                        last = t.submit = now();
                    if constexpr (mode == Probe::latency)
                        if (id == 2 || (ring && !scorer))
                            t.submit = now();
                    auto tick = [&](long long &field) {
                        if constexpr (mode == Probe::stages) {
                            const auto at = now();
                            field += at - last;
                            last = at;
                        }
                    };
                    auto rebuild = [&] {
                        if (policy == Join::tree) {
                            row_ = slot.parts[0];
                            row_.cov /= double(n - 1);
                        } else
                            summarize(slot, policy == Join::steal ? 24 : workers);
                        tick(t.merge);
                        update();
                        tick(t.ema);
                        factorize(models[1 - prior % 2]);
                        tick(t.llt);
                    };
                    // E 与 spin 对照使用相同的信号量，区别仅为短自旋后的等待策略。
                    if (updater) {
                        for (unsigned j = 1; !request.try_acquire(); ++j) {
                            check();
                            if (policy == Join::sleep && j >= 128) {
                                if constexpr (mode == Probe::stages)
                                    ++t.parks;
                                if (request.try_acquire_for(std::chrono::milliseconds(1)))
                                    break;
                            } else if (j % 4096 == 0)
                                std::this_thread::yield();
                        }
                        tick(t.start_wait);
                        if constexpr (mode == Probe::stages)
                            t.active = last;
                        rebuild();
                        publish(version, prior + 1);
                        if constexpr (mode == Probe::stages)
                            t.finish = now();
                        continue;
                    }
                    // D 生产者仅受环容量限制。每个评分线程直接等待对应的三个生产者。
                    if (ring) {
                        if (!scorer) {
                            if (i >= 4)
                                await(released, i - 3);
                        } else {
                            const int end = (!rank && refresh) ? workers : 3 * (rank + 1);
                            for (int j = rank * 3; j < end; ++j)
                                await(producers.done[j], i + 1);
                        }
                    } else if (rank)
                        await(group.start, i + 1);
                    else if (scorer) {
                        if (policy == Join::last && i)
                            await(released, i);
                        await(published, i + 1);
                    } else if (i >= 2)
                        await(released, i - 1);
                    tick(t.start_wait);
                    if (scorer && prior && (i - 1) % k == 0 && ((offload && !rank) || (ring && rank))) {
                        await(version, prior);
                        tick(t.model_wait);
                    }
                    if constexpr (mode == Probe::stages)
                        t.active = last;
                    if constexpr (mode == Probe::latency)
                        if (id == 2 || (ring && !scorer))
                            t.active = now();
                    if (!rank && !ring) {
                        if (!scorer && policy == Join::steal)
                            for (auto &claim : claims)
                                claim.value.store(0, std::memory_order_relaxed);
                        publish(group.start, i + 1);
                    }
                    if (!scorer) {
                        if constexpr (mode == Probe::stages)
                            if (policy == Join::steal)
                                tick(t.dispatch);
                        auto block = [&](int index, int blocks) {
                            const auto begin = n * index / blocks, width = n * (index + 1) / blocks - begin;
                            if (!width)
                                return;
                            AotPixelD20::apply(input.data() + (i * n + begin) * 108,
                                               slot.line.data() + begin * 20, width);
                            tick(t.project);
                            if (refresh) {
                                statistics(slot.line.middleCols(begin, width), scratch_[rank],
                                           slot.parts[index]);
                                tick(t.local);
                            }
                            if constexpr (mode == Probe::stages)
                                ++t.blocks;
                        };
                        // C 每人四块，先取本地任务，再按环序窃取未领取的块。
                        if (policy == Join::steal) {
                            for (int j = 0; j < workers; ++j) {
                                const int owner = (rank + j) % workers;
                                for (;;) {
                                    const auto index =
                                        claims[owner].value.fetch_add(1, std::memory_order_relaxed);
                                    if (index >= 4)
                                        break;
                                    tick(t.dispatch);
                                    block(owner * 4 + index, 24);
                                }
                            }
                            tick(t.dispatch);
                        } else
                            block(rank, workers);
                        if (ring) {
                            publish(producers.done[rank], i + 1);
                            continue;
                        }
                        // A 每个子树的根只发布一次，父节点在采样行同时做二元归约。
                        if (policy == Join::tree) {
                            for (int step = 1; step < workers && !(rank & step); step *= 2) {
                                if (rank + step >= workers)
                                    break;
                                await(producers.done[rank + step], i + 1);
                                tick(t.join_wait);
                                if (refresh) {
                                    combine(slot, rank, step);
                                    tick(t.merge);
                                }
                            }
                        } else if (!rank) {
                            for (int j = 1; j < workers; ++j)
                                await(producers.done[j], i + 1);
                            tick(t.join_wait);
                        }
                        if (rank)
                            publish(producers.done[rank], i + 1);
                        else {
                            if (offload && refresh)
                                request.release();
                            publish(published, i + 1);
                        }
                        continue;
                    }
                    if (!rank && refresh && !offload) {
                        rebuild();
                        if (ring)
                            publish(version, prior + 1);
                    }
                    auto &x = white_[rank];
                    auto &model = models[prior % 2];
                    auto *y = output.data() + i * n;
                    center_transpose(slot.line.middleCols(first, len), x, model.mean);
                    tick(t.center);
                    model.factor.matrixL().solveInPlace(x);
                    tick(t.solve);
                    Eigen::Map<Eigen::RowVectorXd>(y + first, len) = x.colwise().norm();
                    tick(t.norm);
                    // B 第二个到达的评分线程归一化并释放槽位。下一行由 S0 等待发布。
                    if (policy == Join::last) {
                        const auto ticket = arrivals.value.fetch_add(1, std::memory_order_acq_rel);
                        tick(t.join_wait);
                        if (ticket % 2 == 0)
                            continue;
                    } else if (rank) {
                        publish(scorers.done[1], i + 1);
                        continue;
                    } else {
                        await(scorers.done[1], i + 1);
                        tick(t.join_wait);
                    }
                    if (config_.normalise_md) {
                        Eigen::Map<Eigen::RowVectorXd> z{y, static_cast<Eigen::Index>(n)};
                        z.array() -= z.mean();
                        z /= std::sqrt(z.squaredNorm() / n);
                    }
                    tick(t.normalize);
                    if constexpr (mode != Probe::off)
                        t.finish = now();
                    publish(released, i + 1);
                }
            } catch (...) {
                errors[id] = std::current_exception();
                stop.store(true, std::memory_order_relaxed);
            }
        }
        for (auto e : errors)
            if (e)
                std::rethrow_exception(e);
    }
};
JoinStream::JoinStream(ErxConfig c, std::span<const double> w, std::span<const double> history, Join p)
    : state_(std::make_unique<State>(c, w, history, p)) {}
JoinStream::~JoinStream() = default;
// 探针模式在并行区外分派。
void JoinStream::run(std::span<const double> x, std::span<double> y, Probe mode, std::span<JoinTrace> t) {
    switch (mode) {
    case Probe::off:
        return state_->execute<Probe::off>(x, y, t);
    case Probe::latency:
        return state_->execute<Probe::latency>(x, y, t);
    case Probe::stages:
        return state_->execute<Probe::stages>(x, y, t);
    }
}
} // namespace hyperad::detail
