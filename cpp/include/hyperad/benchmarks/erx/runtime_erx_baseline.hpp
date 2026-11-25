#pragma once

#include "hyperad/erx/erx_config.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace hyperad::baseline {

// 保留固定维数特化的位置；当前实现按运行时配置分配全部状态和工作区。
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

}  // namespace hyperad::baseline
