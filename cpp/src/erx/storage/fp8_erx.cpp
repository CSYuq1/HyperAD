// E4M3FN 查表实现 ERX，所有流内数值和累加器每步舍入到一字节。
#include "hyperad/erx/storage/fp8_erx.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace hyperad::fp8 {
// 离线生成与 erx_convert_scan 相同的稀疏模式，权重在首行前舍入。
Detector::Detector(const Tables& tables, int dimension)
    : op(tables), d(dimension ? dimension : 108) {
    if (d <= 0 || d > 108) throw std::invalid_argument("Invalid Beach dimension");
    projected.resize(d);
    work.resize(d);
    mean.resize(d);
    cov.resize(d * d);
    factor.resize(d * d);
    if (!dimension) return;
    std::mt19937_64 engine{23};
    const double density = 1 / std::sqrt(108.);
    const Byte weight = encode(1 / std::sqrt(density * d));
    std::bernoulli_distribution present{density}, positive{.5};
    weights.resize(d);
    for (auto& row : weights)
        for (int b = 0; b < 108; ++b)
            if (present(engine)) row.push_back({b, static_cast<Byte>(positive(engine) ? weight : weight ^ 128)});
}

// 零填充到 512，成对求均值避免直接累加 452 项溢出。末尾做样本数修正。
Byte Detector::reduce(const Row& row, Byte scale) const {
    std::array<Byte, 256> tmp{};
    for (int i = 0; i < 226; ++i) tmp[i] = op.average[row[2*i]][row[2*i+1]];
    for (int n = 128; n; n /= 2)
        for (int i = 0; i < n; ++i) tmp[i] = op.average[tmp[2*i]][tmp[2*i+1]];
    return op.mul[tmp[0]][scale];
}

// 当前行中心化后计算下三角协方差并更新 EMA。原 1e-5 在 E4M3FN 下舍入为零。
void Detector::update() {
    const auto ema = [&](Byte old, Byte sample) -> Byte {
        return seen ? op.add[old][op.mul[momentum][op.add[sample][old ^ 128]]] : sample;
    };
    Row products;
    for (int i = 0; i < d; ++i) {
        const Byte m = reduce(projected[i], mean_scale);
        mean[i] = ema(mean[i], m);
        for (int p = 0; p < 452; ++p) work[i][p] = op.add[projected[i][p]][m ^ 128];
        for (int j = 0; j <= i; ++j) {
            for (int p = 0; p < 452; ++p) products[p] = op.mul[work[i][p]][work[j][p]];
            auto& entry = cov[i*d+j];
            entry = ema(entry, reduce(products, cov_scale));
        }
    }
}

// 检查每个主元；遇非正值立即停止，不对负数开方。
bool Detector::cholesky(Byte loading) {
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
            Byte v = cov[i*d+j];
            if (i == j) v = op.add[v][loading];
            for (int k = 0; k < j; ++k)
                v = op.add[v][op.mul[factor[i*d+k]][factor[j*d+k]] ^ 128];
            if (i == j) {
                if (!v || v >= 128) return false;
                factor[i*d+i] = op.root[v];
            } else {
                factor[i*d+j] = op.div[v][factor[j*d+j]];
            }
        }
    }
    return true;
}

// 仅本次求解使用附加对角项，背景状态不回写。记录所有重试。
void Detector::score(std::span<Byte> output) {
    Byte loading = 0;
    while (!cholesky(loading)) {
        if (loading == 126) throw std::domain_error("FP8 Cholesky failed at maximum loading");
        // 首次取最小正规数，此后每次指数加一，最大饱和值为 448。
        loading = std::min(126, loading + 8);
        ++retries;
    }
    if (loading) ++regularized;
    max_loading = std::max(max_loading, loading);
    for (int i = 0; i < d; ++i) {
        auto& y = work[i];
        for (int p = 0; p < 452; ++p) y[p] = op.add[projected[i][p]][mean[i] ^ 128];
        for (int j = 0; j < i; ++j) {
            const auto& mult = op.mul[factor[i*d+j] ^ 128];
            for (int p = 0; p < 452; ++p) y[p] = op.add[y[p]][mult[work[j][p]]];
        }
        for (auto& v : y) v = op.div[v][factor[i*d+i]];
    }
    // 在工作区内成对累加平方和，奇数项直接传递到下一层。
    for (auto& row : work)
        for (auto& v : row) v = op.mul[v][v];
    for (int n = d; n > 1; n = (n + 1) / 2)
        for (int j = 0; j < n / 2; ++j)
            for (int p = 0; p < 452; ++p)
                work[j][p] = op.add[work[j][p]][work[j + (n+1)/2][p]];
    Row squares;
    auto& distances = work[0];
    for (auto& v : distances) v = op.root[v];
    const Byte m = reduce(distances, mean_scale);
    for (int p = 0; p < 452; ++p) {
        const Byte v = op.add[distances[p]][m ^ 128];
        distances[p] = v;
        squares[p] = op.mul[v][v];
    }
    const Byte sigma = op.root[reduce(squares, mean_scale)];
    if (!sigma) ++constant_scores;
    for (int p = 0; p < 452; ++p) output[p] = sigma ? op.div[distances[p]][sigma] : 0;
}

// 全波段直接复制；投影路径保留奇偶两个八位累加器。
bool Detector::process(std::span<const Byte> input, std::span<Byte> output) {
    if (input.size() != 452 * 108 || output.size() != 452) throw std::invalid_argument("Bad line shape");
    for (int i = 0; i < d; ++i) {
        for (int p = 0; p < 452; ++p) {
            const Byte* x = input.data() + p * 108;
            if (weights.empty()) {
                projected[i][p] = x[i];
                continue;
            }
            Byte acc[2]{};
            int k = 0;
            for (auto term : weights[i]) {
                auto& v = acc[k++ % 2];
                v = op.add[v][op.mul[term.weight][x[term.band]]];
            }
            projected[i][p] = op.add[acc[0]][acc[1]];
        }
    }
    update();
    if (++seen < 99) return false;
    score(output);
    return true;
}
} // namespace hyperad::fp8
