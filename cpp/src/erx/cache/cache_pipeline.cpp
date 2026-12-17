// 缓存实验的工作区、分块转置、统计合并和背景更新。
#include "hyperad/erx/cache/cache_pipeline.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace hyperad::detail {
template <int N>
void HotPipeline::tile(const Eigen::Ref<const Line> &line, Rows &rows, Eigen::Index d, Eigen::Index p) const {
    Eigen::Matrix<double, N, N> block = line.block<N, N>(d, p);
    block.transposeInPlace();
    for (int k = 0; k < N; ++k)
        rows.row(d + k).segment<N>(p).array() = block.col(k).transpose().array() - background_.mean[d + k];
}

// 20 维分成 8+8+4。末尾不足 4 个像素直接写入行主序工作区。
void HotPipeline::center_transpose(const Eigen::Ref<const Line> &line, Rows &rows) const {
    Eigen::Index p = 0;
    for (; p + 8 <= line.cols(); p += 8) {
        tile<8>(line, rows, 0, p);
        tile<8>(line, rows, 8, p);
        tile<4>(line, rows, 16, p);
        tile<4>(line, rows, 16, p + 4);
    }
    if (p + 4 <= line.cols()) {
        for (int d = 0; d < 20; d += 4)
            tile<4>(line, rows, d, p);
        p += 4;
    }
    for (; p < line.cols(); ++p)
        rows.col(p) = line.col(p) - background_.mean;
}

// 加回各分块均值相对整行均值的偏移项，按固定块序合并。
void HotPipeline::summarize(const Slot &slot) {
    const auto n = config_.pixels;
    const auto size = [&](int j) { return n * (j + 1) / team_.producers - n * j / team_.producers; };
    row_.mean.setZero();
    for (int j = 0; j < team_.producers; ++j)
        row_.mean += slot.parts[j].mean * double(size(j));
    row_.mean /= double(n);
    row_.cov.setZero();
    for (int j = 0; j < team_.producers; ++j) {
        const auto &part = slot.parts[j];
        row_.cov += part.cov;
        const Mean delta = part.mean - row_.mean;
        row_.cov.selfadjointView<Eigen::Lower>().rankUpdate(delta, double(size(j)));
    }
    row_.cov /= double(n - 1);
}

// 只有评分组长更新流状态，每行恰好一次。
void HotPipeline::update() {
    row_.cov.diagonal().array() += 1e-5;
    if (seen_++ == 0)
        background_ = row_;
    else {
        background_.mean -= (background_.mean - row_.mean) * config_.momentum;
        background_.cov -= (background_.cov - row_.cov) * config_.momentum;
    }
}

// 分解一次，整组只读共享分解结果。
void HotPipeline::factorize() {
    row_.cov = background_.cov;
    row_.cov.diagonal().array() += 1e-5;
    factor_.compute(row_.cov);
    if (factor_.info() != Eigen::Success)
        throw std::domain_error("Fused Cholesky failed");
}

// 所有行工作区在回放前分配。限于已测试组合，避免空分块。
HotPipeline::HotPipeline(ErxConfig config, std::span<const double> weights, HotTeam team) : config_(config), team_(team) {
    const auto n = config.pixels;
    if (config.bands != 108 || config.projection_dims != 20 || n < 2 ||
        n > std::numeric_limits<std::size_t>::max() / 108 ||
        !std::ranges::equal(weights, AotPixelD20::weights))
        throw std::invalid_argument("Expected D20 seed 23");
    if (!std::ranges::any_of(
            hot_teams,
            [team](HotTeam t) { return t.producers == team.producers && t.scorers == team.scorers; }) ||
        n < static_cast<std::size_t>(std::max(team.producers, team.scorers)))
        throw std::invalid_argument("Invalid hybrid team");
    for (auto &slot : slots_)
        slot.line.resize(20, n);
    for (int j = 0; j < team.producers; ++j)
        scratch_[j].resize(20, n * (j + 1) / team.producers - n * j / team.producers);
    for (int j = 0; j < team.scorers; ++j)
        white_[j].resize(20, n * (j + 1) / team.scorers - n * j / team.scorers);
}

} // namespace hyperad::detail
