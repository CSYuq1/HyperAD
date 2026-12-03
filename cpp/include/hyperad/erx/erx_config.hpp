// 定义 Eigen 和手写 ERX 共用的输入尺寸、投影、预热及背景更新配置。

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace hyperad {

struct ErxConfig {
    std::size_t bands = 0;  // 每个输入像素的原始光谱波段数。
    std::size_t pixels = 0;  // 每条扫描线包含的像素数，样本协方差要求至少两个像素。
    std::size_t buffer_len = 99;  // 从第几行开始写出分数（从 1 计）；0 和 1 都在首行出分。
    std::optional<std::size_t> projection_dims = 5;  // 投影后的分量数；nullopt 表示保留原始波段。
    double momentum = 0.1;  // 当前行统计量在背景更新中的权重，取值范围 [0, 1]。
    bool normalise_md = false;  // 是否用本行距离的均值与总体标准差标准化分数。
    std::uint64_t seed = 0;  // 生成随机投影权重的种子；显式传入权重时不参与计算。
};

}  // namespace hyperad
