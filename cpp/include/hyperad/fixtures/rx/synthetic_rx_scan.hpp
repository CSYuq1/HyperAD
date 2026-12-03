// 声明 RX 测试与测速共用的合成扫描数据和背景因子生成接口。

#pragma once

#include "hyperad/rx/rx_threshold_scorer.hpp"

#include <cstddef>
#include <vector>

namespace hyperad::rx_fixture {

// 固定场景参数用于复现输入，波段数和行宽由 ScanShape 传入。
inline constexpr int line_count = 96;  // 每个合成场景生成的扫描线数。
inline constexpr float threshold = 160.0F;  // 与白化向量的平方范数比较的告警阈值。
inline constexpr unsigned seed = 20261120;  // 生成合成背景和异常位置的固定种子。

struct ScanShape {
    std::size_t bands;  // 每个输入像素的原始光谱波段数。
    std::size_t pixels_per_line;  // 合成场景的扫描行宽，单位为像素。
};

using Scan = std::vector<std::vector<float>>;

// 返回按行存储的 bands × bands 合成背景因子。
[[nodiscard]] std::vector<float> make_factor(std::size_t bands);

// 按给定尺寸生成固定行数的扫描。prevalence 是异常概率，defect_band 从 0 开始。
// shape 指定波段数和行宽；factor 将白化空间映射回输入光谱空间。
[[nodiscard]] Scan make_scan(
    ScanShape shape, rx::CholeskyFactor factor, double prevalence, std::size_t defect_band);

} // namespace hyperad::rx_fixture
