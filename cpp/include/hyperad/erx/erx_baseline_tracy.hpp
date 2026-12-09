// Tracy 版手写 ERX，按行记录处理阶段，按像素记录稀疏点积。
// 声明手写 ERX 对照检测器，并定义固定维数版本的投影、背景更新和评分。

#pragma once
#include <tracy/Tracy.hpp>

#include "hyperad/erx/erx_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace hyperad::profile::baseline {
inline thread_local bool recording = false;

// 用同一个接口选择固定维数实现或运行时维数实现。
template<std::size_t Dimensions = std::dynamic_extent>
class Erx;

template<>
class Erx<std::dynamic_extent> {
public:
    // 行宽至少为 2；波段数和投影维数为正；momentum 属于 [0,1]。
    // 投影开启且未提供权重时，按 seed 生成密度为 1/sqrt(bands) 的稀疏矩阵。
    // 固定权重须按 [projection_dims, bands] 行优先排列；构造后可释放原矩阵。
    // config 指定行宽、维数与更新规则；weights 只在构造期间借用。
    explicit Erx(ErxConfig config, std::span<const double> weights = {});

    // 一次消费一行有限的双精度光谱（像素优先），output 须为行宽大小的独立缓冲区。
    // 预热返回 false 并保留 output；从第 buffer_len 行起写入完整距离并返回 true。
    // 按行标准化时零方差产生 NaN。同一实例由一条流顺序调用。
    [[nodiscard]] bool process_line(std::span<const double> input, std::span<double> output);

private:
    // 将输入投影到内部缓冲区，直通时直接返回输入视图。
    std::span<const double> project(std::span<const double> input);
    // 计算当前行的均值和样本协方差，初始化或更新背景下三角。
    void update_background(std::span<const double> line);
    // 对再次正则化的背景协方差做 Cholesky 分解，写入内部下三角。
    void factorise();
    // 逐像素前代求解并向调用方写入白化向量的二范数。
    void score(std::span<const double> line, std::span<double> output);

    ErxConfig config_;  // 此检测器保存的一份配置，适用于整条输入流。
    std::size_t dims_;  // 实际参与建模的分量数，直通时等于原始波段数。
    std::size_t input_size_;  // 一行输入应含的标量数，即行宽乘原始波段数。
    std::size_t seen_ = 0;  // 预热计数；0 表示尚未初始化背景，达到出分条件后饱和。
    std::vector<std::size_t> offsets_;  // 第 i 个投影分量的非零项范围为 [offsets_[i], offsets_[i+1])。
    std::vector<std::size_t> columns_;  // 每个非零权重对应的原始波段下标，与 weights_ 一一对应。
    std::vector<double> weights_;  // 按投影分量排列的非零权重。
    std::vector<double> projected_;  // 本行投影结果，按像素连续存放各个有效分量。
    std::vector<double> mean_;  // 背景均值，每个有效分量一个值，跨行更新。
    std::vector<double> covariance_;  // 背景样本协方差的 EMA，分解时只读取下三角。
    std::vector<double> line_mean_;  // 本行所有像素的均值向量，长度为有效分量数。
    std::vector<double> factor_;  // 下三角工作区，先累加本行协方差，评分时覆盖为 Cholesky 因子。
    std::vector<double> scratch_;  // 一个像素的临时向量，统计时存中心化分量，评分时存前代解。
};

// 固定维数版本将背景统计和求解工作区保存在定长数组中。
template<std::size_t D>
class Erx {
public:
    // 配置的有效维数必须等于 D（直通时 bands 必须等于 D）。
    // 行宽至少为 2；波段数和投影维数为正；momentum 属于 [0,1]。
    // 投影开启且未提供权重时，按 seed 生成密度为 1/sqrt(bands) 的稀疏矩阵。
    // 固定权重须按 [projection_dims, bands] 行优先排列；构造后可释放原矩阵。
    // config 指定行宽、维数与更新规则；weights 只在构造期间借用。
    explicit Erx(ErxConfig config, std::span<const double> weights = {});

    // 一次消费一行有限的双精度光谱（像素优先），output 须为行宽大小的独立缓冲区。
    // 预热返回 false 并保留 output；从第 buffer_len 行起写入完整距离并返回 true。
    // 按行标准化时零方差产生 NaN。同一实例由一条流顺序调用。
    [[nodiscard]] bool process_line(std::span<const double> input, std::span<double> output);

private:
    // 将输入投影到内部缓冲区，直通时直接返回输入视图。
    std::span<const double> project(std::span<const double> input);
    // 计算当前行的均值和样本协方差，初始化或更新背景下三角。
    void update_background(std::span<const double> line);
    // 对再次正则化的背景协方差做 Cholesky 分解，写入内部下三角。
    void factorise();
    // 逐像素前代求解并向调用方写入白化向量的二范数。
    void score(std::span<const double> line, std::span<double> output);

    ErxConfig config_;  // 此检测器保存的一份配置，适用于整条输入流。
    std::size_t input_size_;  // 一行输入应含的标量数，即行宽乘原始波段数。
    std::size_t seen_ = 0;  // 预热计数；0 表示尚未初始化背景，达到出分条件后饱和。
    std::vector<std::size_t> offsets_;  // 第 i 个投影分量的非零项范围为 [offsets_[i], offsets_[i+1])。
    std::vector<std::size_t> columns_;  // 每个非零权重对应的原始波段下标，与 weights_ 一一对应。
    std::vector<double> weights_;  // 按投影分量排列的非零权重。
    std::vector<double> projected_;  // 本行投影结果，按像素连续存放各个有效分量。
    std::array<double, D> mean_{};  // 背景均值，每个有效分量一个值，跨行更新。
    std::array<double, D> line_mean_{};  // 本行所有像素的均值向量，长度为有效分量数。
    std::array<double, D> scratch_{};  // 一个像素的临时向量，统计时存中心化分量，评分时存前代解。
    std::array<double, D * D> covariance_{};  // 背景样本协方差的 EMA，分解时只读取下三角。
    std::array<double, D * D> factor_{};  // 下三角工作区，先累加本行协方差，评分时覆盖为 Cholesky 因子。
};

extern template class Erx<1>;
extern template class Erx<3>;
extern template class Erx<5>;

namespace fixed_detail {

inline constexpr double ridge = 1e-5;  // 每次对角正则化增加的方差，行统计和最终分解分别加一次。

// 检查运行时尺寸的乘积，避免溢出后分配过小的缓冲区。
inline std::size_t product(std::size_t a, std::size_t b) {
    // a、b 是待分配矩阵的两个维数，乘积以元素计。
    if (a && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::length_error("ERX shape overflow");
    return a * b;
}

// 用本行的总体标准差原地标准化；完全相同的零距离会得到 NaN。
inline void normalise(std::span<double> scores) {
    // 测本行分数的均值、总体标准差以及原地标准化。
    ZoneNamed(zone, recording);
    const double mean = std::accumulate(scores.begin(), scores.end(), 0.0) / scores.size();  // 标准化前本行所有像素距离的算术平均值。
    double sum = 0;  // 所有像素距离对本行均值的离差平方和。
    // value 引用一个像素的距离；先中心化，统计平方和后再统一缩放。
    for (double& value : scores) {
        value -= mean;
        sum += value * value;
    }
    const double sigma = std::sqrt(sum / scores.size());  // 本行所有距离的总体标准差，除数为像素数。
    for (double& value : scores) value /= sigma;
}

}  // namespace fixed_detail

// 一次分配工作区，并将固定矩阵或随机生成的非零权重按投影分量压缩存储。
template<std::size_t D>
Erx<D>::Erx(ErxConfig config, std::span<const double> weights)
    : config_(config), input_size_(fixed_detail::product(config.pixels, config.bands)) {
    if (D == 0 || D != config.projection_dims.value_or(config.bands) || !config.bands || config.pixels < 2 ||
        !(0 <= config.momentum && config.momentum <= 1))
        throw std::invalid_argument("Invalid ERX configuration");
    if (!weights.empty() && (!config.projection_dims || weights.size() != fixed_detail::product(D, config.bands)))
        throw std::invalid_argument("Invalid ERX projection shape");

    if (!config.projection_dims) return;

    projected_.resize(fixed_detail::product(config.pixels, D));
    std::mt19937_64 generator{config.seed};  // 按配置种子初始化，依次生成各位置的非零选择和符号。
    const double density = 1 / std::sqrt(config.bands);  // 随机投影中每个权重非零的概率，为原始波段数平方根的倒数。
    const double scale = 1 / std::sqrt(density * D);  // 非零随机权重的绝对值，用于补偿稀疏采样和投影维数。
    std::bernoulli_distribution present{density};  // 抽样决定当前矩阵位置是否非零。
    std::bernoulli_distribution positive{0.5};  // 为已选中的非零权重等概率分配正负号。
    offsets_.reserve(D + 1);
    offsets_.push_back(0);
    // i 选择投影分量，b 遍历该分量可能使用的原始波段。
    for (std::size_t i = 0; i < D; ++i) {
        for (std::size_t b = 0; b < config.bands; ++b) {
            double weight = 0;  // 当前输出分量与输入波段之间的投影系数；零项不存储。
            if (!weights.empty()) weight = weights[i * config.bands + b];
            else if (present(generator)) weight = positive(generator) ? scale : -scale;
            if (!std::isfinite(weight)) throw std::invalid_argument("Nonfinite ERX projection");
            if (weight == 0) continue;
            columns_.push_back(b);
            weights_.push_back(weight);
        }
        offsets_.push_back(weights_.size());
    }
}

// 按像素读取连续波段，只对每个投影分量的非零权重做乘加。
template<std::size_t D>
std::span<const double> Erx<D>::project(std::span<const double> input) {
    // 测整行投影，包含所有 project_pixel 子区间。全波段直通时只执行判断和返回。
    ZoneNamed(zone, recording);
    if (!config_.projection_dims) return input;
    for (std::size_t p = 0; p < config_.pixels; ++p) {
        // p 是行内像素号；i 是输出分量号，k 是该分量非零权重的存储下标。
        // 每个像素记录一次，覆盖读取其光谱、计算所有投影分量的稀疏点积以及写回。
        ZoneNamedN(pixelZone, "project_pixel", recording);
        auto spectrum = input.subspan(p * config_.bands, config_.bands);  // 借用当前像素连续的输入波段，生命周期限于本次评分或投影。
        for (std::size_t i = 0; i < D; ++i) {
            double value = 0;  // 当前像素与投影矩阵第 i 行的点积累加器。
            for (auto k = offsets_[i]; k < offsets_[i + 1]; ++k)
                value += spectrum[columns_[k]] * weights_[k];
            projected_[p * D + i] = value;
        }
    }
    return projected_;
}

// 用行均值中心化后累加下三角，以 pixels-1 归一化，加入正则项再做 EMA。
template<std::size_t D>
void Erx<D>::update_background(std::span<const double> line) {
    // 测本行各分量的均值、下三角样本协方差及正则化，再初始化或更新背景。
    ZoneNamed(zone, recording);
    // line 按像素优先排列；p 是像素号，i、j 是有效分量，协方差只需 j ≤ i 的部分。
    std::fill(line_mean_.begin(), line_mean_.end(), 0);
    for (std::size_t p = 0; p < config_.pixels; ++p)
        for (std::size_t i = 0; i < D; ++i)
            line_mean_[i] += line[p * D + i];
    // value 此时是一个分量在所有像素上的总和，原地除以行宽得到均值。
    for (auto& value : line_mean_) value /= config_.pixels;

    // 分解前复用 factor_ 保存当前行的协方差累加值。
    std::fill(factor_.begin(), factor_.end(), 0);
    for (std::size_t p = 0; p < config_.pixels; ++p) {
        for (std::size_t i = 0; i < D; ++i)
            scratch_[i] = line[p * D + i] - line_mean_[i];
        for (std::size_t i = 0; i < D; ++i)
            for (std::size_t j = 0; j <= i; ++j)
                factor_[i * D + j] += scratch_[i] * scratch_[j];
    }
    for (std::size_t i = 0; i < D; ++i) {
        if (seen_ == 0) mean_[i] = line_mean_[i];
        else mean_[i] -= (mean_[i] - line_mean_[i]) * config_.momentum;
        for (std::size_t j = 0; j <= i; ++j) {
            const auto k = i * D + j;  // 矩阵下三角元素 (i,j) 的行优先偏移。
            double value = factor_[k] / (config_.pixels - 1);  // 当前行第 (i,j) 项的样本协方差，对角项随后加正则。
            if (i == j) value += fixed_detail::ridge;
            if (seen_ == 0) covariance_[k] = value;
            else covariance_[k] -= (covariance_[k] - value) * config_.momentum;
        }
    }
}

// i、j 指向因子的行和列，k 遍历两行中已经求出的公共前缀 [0,j)。
template<std::size_t D>
void Erx<D>::factorise() {
    // 测对背景协方差加对角正则项，以及下三角 Cholesky 因子的计算。
    ZoneNamed(zone, recording);
    for (std::size_t i = 0; i < D; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double value = covariance_[i * D + j];  // 从该协方差元素减去已知分量的乘积后得到分解余项。
            if (i == j) value += fixed_detail::ridge;
            for (std::size_t k = 0; k < j; ++k)
                value -= factor_[i * D + k] * factor_[j * D + k];
            if (i == j && !(value > 0))
                throw std::domain_error("ERX covariance is not positive definite");
            factor_[i * D + j] = i == j ? std::sqrt(value) : value / factor_[j * D + j];
        }
    }
}

// 对像素 p 前代：i 是正在求解的分量，j 遍历已求出的分量；output[p] 接收完整距离。
template<std::size_t D>
void Erx<D>::score(std::span<const double> line, std::span<double> output) {
    // 测整行像素的中心化、前代、平方和与开方，直到写完马氏距离。
    ZoneNamed(zone, recording);
    for (std::size_t p = 0; p < config_.pixels; ++p) {
        double sum = 0;  // 当前像素所有已解白化分量的平方和。
        for (std::size_t i = 0; i < D; ++i) {
            double value = line[p * D + i] - mean_[i];  // 中心化后再逐项扣除已解分量的贡献。
            for (std::size_t j = 0; j < i; ++j) value -= factor_[i * D + j] * scratch_[j];
            scratch_[i] = value / factor_[i * D + i];
            sum += scratch_[i] * scratch_[i];
        }
        output[p] = std::sqrt(sum);
    }
}

// 先检查两个缓冲区的长度，再消费本行；计数在完成预热后饱和。
template<std::size_t D>
bool Erx<D>::process_line(std::span<const double> input, std::span<double> output) {
    // 测整行检测，包含尺寸检查、投影、背景更新、预热判断、分解、评分和可选标准化。
    ZoneNamed(zone, recording);
    if (input.size() != input_size_ || output.size() != config_.pixels)
        throw std::invalid_argument("Invalid ERX line or output shape");
    auto line = project(input);  // 直通时借用 input，投影时借用对象的 projected_。
    update_background(line);
    if (seen_ == 0 || seen_ < config_.buffer_len) ++seen_;
    if (seen_ < config_.buffer_len) return false;
    factorise();
    score(line, output);
    if (config_.normalise_md) fixed_detail::normalise(output);
    return true;
}

}  // namespace hyperad::profile::baseline
