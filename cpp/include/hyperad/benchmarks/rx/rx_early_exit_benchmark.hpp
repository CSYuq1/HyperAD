#pragma once

#include "hyperad/rx/rx_threshold_scorer.hpp"

#include <cstddef>
#include <vector>

namespace hyperad::rx_benchmark {

// 这些参数只用于可复现的合成基准，波段数和行宽由 ScanShape 传入。
inline constexpr int line_count = 96;  // 每个合成场景生成的扫描线数。
inline constexpr int repeats = 5;  // 同一批扫描线参与正式计时的轮数。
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

// 逐像素比较各评分路径。判定不一致时抛出 runtime_error，否则打印校验摘要。
// scan 持有整批输入，shape 描述每行的布局；scorer 借用 factor 并写入本行各方法的判定。
void validate(const Scan& scan, ScanShape shape, rx::Scorer& scorer, rx::CholeskyFactor factor);

// 在同一批扫描线上预热并重复计时，输出每种方法的延迟和吞吐。
// scan、shape 与 factor 对所有计时路径相同；scorer 的工作区在多轮测量间复用。
void benchmark(const Scan& scan, ScanShape shape, rx::Scorer& scorer, rx::CholeskyFactor factor);

}
