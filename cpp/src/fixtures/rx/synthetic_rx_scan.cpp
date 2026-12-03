// 用固定种子生成 RX 实验的合成背景因子和含注入异常的扫描线。

#include "hyperad/fixtures/rx/synthetic_rx_scan.hpp"

#include <random>

namespace hyperad::rx_fixture {

// 构造对角线为正的合成因子。上三角由缓冲区初始化为零。
std::vector<float> make_factor(std::size_t bands) {
    std::vector<float> factor(bands * bands);  // 各评分方法共享的合成下三角因子，按行存放。
    // i、j 是下三角因子的行、列；每行对应一个输出波段。
    for (std::size_t i = 0; i < bands; ++i) {
        factor[i * bands + i] = 0.8F + 0.006F * i;
        for (std::size_t j = 0; j < i; ++j) {
            factor[i * bands + j] = 0.12F / (1 + i - j);
        }
    }
    return factor;
}

// 从固定种子生成背景样本，再向随机选中的像素注入指定分量的异常。
Scan make_scan(ScanShape shape, rx::CholeskyFactor factor, double prevalence, std::size_t defect_band) {
    auto rng = std::mt19937(seed);  // 固定种子随机引擎，使不同评分方法可以复用同一批输入。
    std::normal_distribution<float> gaussian;  // 白化空间中各背景分量使用的标准正态分布。
    auto defective = std::bernoulli_distribution(prevalence);  // 按 prevalence 抽样决定某个像素是否注入异常。
    const auto bands = shape.bands;  // 每个光谱含有的波段数，也是前代求解的维数。
    Scan scan(line_count, std::vector<float>(shape.pixels_per_line * bands));  // 本场景所有扫描线，行内按像素连续存放各波段。
    std::vector<float> whitened(bands);  // 当前像素在白化空间中的分量，注入异常后再映射回光谱空间。
    // line 引用待填的扫描线；pixel 为行内像素号，component 引用本像素的一个白化分量。
    for (auto& line : scan) {
        for (std::size_t pixel = 0; pixel < shape.pixels_per_line; ++pixel) {
            for (auto& component : whitened) {
                component = gaussian(rng);
            }
            if (defective(rng)) {
                whitened[defect_band] += 18.0F;
            }
            // 白化空间里注入异常，再用 x = L * y 将样本映射回光谱空间。
            for (std::size_t i = 0; i < bands; ++i) {
                // i 是输出波段；j 遍历前 i+1 个白化分量，value 累加 L 的第 i 行与它们的点积。
                float value = 0.0F;
                for (std::size_t j = 0; j <= i; ++j) {
                    value += factor[i * bands + j] * whitened[j];
                }
                line[pixel * bands + i] = value;
            }
        }
    }
    return scan;
}

}
