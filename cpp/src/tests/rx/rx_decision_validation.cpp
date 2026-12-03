// 逐像素核对各 RX 评分路径的告警判定，并汇总提前退出和实际求解分量数。

#include "hyperad/fixtures/rx/synthetic_rx_scan.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
namespace rx = hyperad::rx;
using hyperad::rx_fixture::Scan;
using hyperad::rx_fixture::ScanShape;
using hyperad::rx_fixture::threshold;

// 校验各评分路径的输出，并统计提前退出像素数和每像素平均求解分量数。
void validate(const Scan& scan, ScanShape shape, rx::Scorer& scorer, rx::CholeskyFactor factor) {
    std::vector<std::uint8_t> reference(shape.pixels_per_line);  // 完整标量路径对本行各像素的 0/1 判定，用作参照。
    std::vector<std::uint8_t> checkpoint(shape.pixels_per_line);  // 每八个分量检查一次阈值的路径对本行的判定。
    std::vector<std::uint8_t> simd(shape.pixels_per_line);  // 分块评分路径对本行各像素的判定。
    std::size_t checked_components = 0;  // 全场景逐像素前代实际求解的分量总数。
    std::size_t alarms = 0;  // 与完整评分一致的告警像素累计数。
    std::size_t early_alarms = 0;  // 尚未求完全部波段就越过阈值的像素数。

    // line 引用 scan 中的一行；pixel 是该行三组判定中同一像素的下标。
    for (const auto& line : scan) {
        // 用完整标量评分逐像素核对提前退出和分块评分。
        scorer.score_line_scalar(line, factor, threshold, reference);
        scorer.score_line_checkpoint8(line, factor, threshold, checkpoint);
        scorer.score_line_simd(line, factor, threshold, simd);
        for (std::size_t pixel = 0; pixel < shape.pixels_per_line; ++pixel) {
            const rx::Spectrum spectrum{line.data() + pixel * shape.bands, shape.bands};  // 借用当前像素连续的输入波段，生命周期限于本次评分或投影。
            const auto early = scorer.score_pixel_checkpoint8(spectrum, factor, threshold);  // 当前像素的提前退出判定及实际求解的分量数。
            if (early.alarm != reference[pixel] || reference[pixel] != checkpoint[pixel]
                || reference[pixel] != simd[pixel]) {
                throw std::runtime_error("RX decisions disagree");
            }
            alarms += early.alarm;
            early_alarms += early.components < shape.bands;
            checked_components += early.components;
        }
    }

    const auto decisions = scan.size() * shape.pixels_per_line;  // 全场景参与比较的像素数，用作平均求解分量数的分母。
    std::cout << "decisions=" << decisions << " mismatches=0 alarms=" << alarms
              << " early_alarms=" << early_alarms
              << " mean_components=" << static_cast<double>(checked_components) / decisions
              << '\n';
}

} // namespace

int rx_decision_validation(int, char**)
{
    namespace fixture = hyperad::rx_fixture;
    try {
        constexpr fixture::ScanShape shape{13, 31};
        rx::Scorer scorer{shape.bands};
        const auto factor = fixture::make_factor(shape.bands);
        for (const double prevalence : {0.001, 0.5}) {
            for (const std::size_t defect_band : {std::size_t{0}, shape.bands - 1}) {
                const auto scan = fixture::make_scan(shape, factor, prevalence, defect_band);
                validate(scan, shape, scorer, factor);
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
