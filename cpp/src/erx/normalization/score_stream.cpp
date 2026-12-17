// 分数校准实验。沿用 background/ema.cpp 的私有 B16 核心，固定 6+2 和 K=16。
#include "hyperad/erx/normalization/score_stream.hpp"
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
#include <limits>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <thread>

namespace hyperad::detail {

struct ScoreStream::State {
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

    struct Model {
        Mean mean;
        Eigen::LLT<Cov> factor;
    };
    ErxConfig config_;
    Calibration policy;
    static constexpr int k = 16, workers = 6;
    bool used = false;
    Slot slots_[2];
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
    void summarize(const Slot &slot) {
        const auto n = config_.pixels;
        const auto size = [&](int j) { return n * (j + 1) / workers - n * j / workers; };
        row_.mean.setZero();
        for (int j = 0; j < workers; ++j)
            row_.mean += slot.parts[j].mean * double(size(j));
        row_.mean /= double(n);
        row_.cov.setZero();
        for (int j = 0; j < workers; ++j) {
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

    // 所有状态只有评分组长写入。E/F/G 先按旧状态评分，再吸收当前行。
    using Vector = Eigen::RowVectorXd;
    Vector scratch, bias;
    double temporal_mean = 0, temporal_var = 0;
    struct Quantiles {
        double median = 0, high = 0;
    };
    std::array<Quantiles, 64> history{};
    size_t observed = 0;

    // 偶数宽度取中间两数的平均。允许改动工作区内元素顺序。
    static double median(Vector &values) {
        auto *begin = values.data();
        auto *mid = begin + values.size() / 2;
        std::nth_element(begin, mid, begin + values.size());
        return values.size() % 2 ? *mid : .5 * (*mid + *std::max_element(begin, mid));
    }

    // 各策略互斥。尺度退化时只中心化，保留所有像素及其原顺序。
    void calibrate(double *data) {
        const auto n = static_cast<Eigen::Index>(config_.pixels);
        Eigen::Map<Vector> y{data, n};
        auto transform = [&](double center, double scale) {
            y.array() -= center;
            if (scale > 1e-12)
                y /= scale;
        };
        switch (policy) {
        case Calibration::row:
            y.array() -= y.mean();
            if (const double sd = std::sqrt(y.squaredNorm() / n); sd > 1e-12)
                y /= sd;
            break;
        case Calibration::raw:
            break;
        case Calibration::mad: {
            scratch = y;
            const auto middle = median(scratch);
            scratch = (y.array() - middle).abs();
            transform(middle, 1.4826 * median(scratch));
            break;
        }
        case Calibration::trimmed: {
            scratch = y;
            auto *p = scratch.data();
            const auto cut = n / 20;
            if (cut) {
                std::nth_element(p, p + cut, p + n);
                std::nth_element(p + cut, p + n - cut, p + n);
            }
            auto central = scratch.segment(cut, n - 2 * cut);
            const double mu = central.mean();
            transform(mu, std::sqrt((central.array() - mu).square().mean()));
            break;
        }
        case Calibration::temporal: {
            const double mu = y.mean(), var = (y.array() - mu).square().mean();
            if (observed)
                transform(temporal_mean, std::sqrt(temporal_var));
            const double weight = observed ? .1 : 1.;
            const double delta = mu - temporal_mean;
            temporal_mean += weight * delta;
            temporal_var = (1 - weight) * (temporal_var + weight * delta * delta) + weight * var;
            break;
        }
        case Calibration::quantile: {
            scratch = y;
            const double mid = median(scratch);
            const auto hi = (95 * n - 1) / 100;
            std::nth_element(scratch.data(), scratch.data() + hi, scratch.data() + n);
            const auto count = std::min(observed, history.size());
            if (count) {
                Quantiles q;
                for (size_t j = 0; j < count; ++j) {
                    q.median += history[j].median;
                    q.high += history[j].high;
                }
                transform(q.median / count, (q.high - q.median) / count);
            }
            history[observed % history.size()] = {mid, scratch[hi]};
            break;
        }
        case Calibration::spatial: {
            // 去除位置相对全线均值的长期偏差。历史区先求均值，此后时间常数约 128 行。
            scratch = y.array() - y.mean();
            y -= bias;
            const double weight = observed < config_.buffer_len - 2 ? 1. / (observed + 1) : 1. / 128;
            bias += (scratch - bias) * weight;
            break;
        }
        }
        ++observed;
    }

    // 初始化只读历史行，所有策略以相同更新频率启动。
    State(ErxConfig cfg, std::span<const double> weights, std::span<const double> init, Calibration p)
        : config_(cfg), policy(p) {
        const auto n = cfg.pixels;
        if (n < 8 || n > init.size() / 108 || cfg.bands != 108 || cfg.projection_dims != 20 ||
            cfg.buffer_len < 3 || init.size() % (108 * n) || init.size() / (108 * n) != cfg.buffer_len - 1 ||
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
        scratch.resize(n);
        bias = Vector::Zero(n);
        Rows initial(20, n);
        Vector distances(n);
        auto &slot = slots_[0];
        for (size_t i = 0; i < cfg.buffer_len - 1; ++i) {
            AotPixelD20::apply(init.data() + i * n * 108, slot.line.data(), n);
            for (int j = 0; j < workers; ++j) {
                auto first = n * j / workers;
                statistics(slot.line.middleCols(first, n * (j + 1) / workers - first), scratch_[j],
                           slot.parts[j]);
            }
            // 用历史区第二行起的因果距离初始化校准器，第一行只初始化背景。
            if (i && policy >= Calibration::temporal) {
                factorize(models[0]);
                center_transpose(slot.line, initial, models[0].mean);
                models[0].factor.matrixL().solveInPlace(initial);
                distances = initial.colwise().norm();
                calibrate(distances.data());
            }
            summarize(slot);
            update();
        }
        factorize(models[0]);
    }

    // 只在阶段测量中读全量时钟，吞吐路径编译期删除探针。
    template <Probe mode>
    void execute(std::span<const double> input, std::span<double> output, std::span<Trace> trace) {
        using enum Point;
        const auto n = config_.pixels, lines = output.size() / n;
        constexpr int total = 8;
        if (used || output.size() % n || input.size() / (108 * n) != lines || input.size() % (108 * n) ||
            (mode != Probe::off && trace.size() != lines * total))
            throw std::invalid_argument("Invalid EMA batch");
        used = true;
        Group compute, score;
        Signal published, released;
        std::atomic<bool> stop = false;
        std::array<std::exception_ptr, 9> errors{};
        // 单写者单调序号。失败时解除所有轮询。
        auto await_signal = [&](Signal &s, size_t seq) {
            for (unsigned j = 1; s.value.load(std::memory_order_acquire) < seq; ++j) {
                if (stop.load(std::memory_order_relaxed))
                    throw std::runtime_error("EMA cancelled");
                if (j % 4096 == 0)
                    std::this_thread::yield();
            }
        };
        auto publish = [](Signal &s, size_t seq) { s.value.store(seq, std::memory_order_release); };
#pragma omp parallel num_threads(total)
        {
            int id = omp_get_thread_num();
            try {
                if (omp_get_num_threads() != total)
                    throw std::runtime_error("Incomplete OpenMP team");
                const bool scorer = id < 2;
                const int rank = scorer ? id : id - 2;
                const int size = scorer ? 2 : workers;
                auto &group = scorer ? score : compute;
                const auto first = n * rank / size, len = n * (rank + 1) / size - first;
                for (size_t i = 0; i < lines; ++i) {
                    auto mark = [&](Point point) {
                        if constexpr (mode == Probe::off)
                            return;
                        if constexpr (mode == Probe::latency)
                            if (!((id == 2 && (point == wait || point == active)) ||
                                  (id == 0 && point == finish)))
                                return;
                        trace[id * lines + i].ns[static_cast<int>(point)] =
                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count();
                    };
                    auto &slot = slots_[i % 2];
                    const bool refresh = i % k == 0;
                    const auto prior = (i + k - 1) / k;
                    const auto current = prior % 2;
                    auto rebuild = [&] {
                        mark(merge);
                        summarize(slot);
                        mark(stats);
                        update();
                        mark(updated);
                        factorize(models[1 - current]);
                        mark(factored);
                    };
                    mark(wait);
                    if (rank)
                        await_signal(group.start, i + 1);
                    else if (scorer)
                        await_signal(published, i + 1);
                    else if (i >= 2)
                        await_signal(released, i - 1);
                    mark(active);
                    if (!rank) {
                        publish(group.start, i + 1);
                        if (scorer && refresh)
                            rebuild();
                    }
                    if (!scorer) {
                        AotPixelD20::apply(input.data() + (i * n + first) * 108,
                                           slot.line.data() + first * 20, len);
                        mark(projected);
                        if (refresh) {
                            statistics(slot.line.middleCols(first, len), scratch_[rank], slot.parts[rank]);
                        }
                        mark(local);
                    }
                    auto *y = output.data() + i * n;
                    if (scorer) {
                        auto &model = models[current];
                        auto &x = white_[rank];
                        mark(solve);
                        center_transpose(slot.line.middleCols(first, len), x, model.mean);
                        mark(prepared);
                        model.factor.matrixL().solveInPlace(x);
                        mark(solved);
                        Eigen::Map<Eigen::RowVectorXd>(y + first, len) = x.colwise().norm();
                    }
                    mark(done);
                    if (rank) {
                        publish(group.done[rank], i + 1);
                        continue;
                    }
                    for (int j = 1; j < size; ++j)
                        await_signal(group.done[j], i + 1);
                    mark(joined);
                    if (scorer) {
                        mark(normalize);
                        calibrate(y);
                    }
                    mark(finish);
                    publish(scorer ? released : published, i + 1);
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

ScoreStream::ScoreStream(ErxConfig c, std::span<const double> w, std::span<const double> init, Calibration p)
    : state_(std::make_unique<State>(c, w, init, p)) {}
ScoreStream::~ScoreStream() = default;

// 在计时循环外选择探针。
void ScoreStream::run(std::span<const double> x, std::span<double> y, Probe mode, std::span<Trace> t) {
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
