// 独立于外部数据的 BIL 投影与严格 FP8 算术、预热和退化输入检查。
#include "hyperad/erx/projection/bil_projection.hpp"
#include "hyperad/erx/storage/fp8_erx.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace {
// BIL 最后 4 个像素必须参与计算，结果对齐旧的逐像素核。
void check_layout() {
    using namespace hyperad::detail;
    std::vector<double> x(108 * 452), bil(x.size()), ref(20 * 452), result(ref.size());
    for (int p = 0; p < 452; ++p)
        for (int b = 0; b < 108; ++b)
            bil[b*452+p] = x[p*108+b] = ((p*31 + b*7) % 109 - 54) / 64.;
    AotPixelD20::apply(x.data(), ref.data(), 452);
    omp_set_num_threads(3);
    BilProjection::apply(bil.data(), result.data(), 452);
    for (std::size_t i = 0; i < ref.size(); ++i)
        if (!(std::abs(ref[i] - result[i]) < 1e-12)) throw std::runtime_error("BIL mismatch");
}

// 校验边界、饱和、舍入到偶数和逐次舍入的效果。
void check_fp8() {
    using namespace hyperad::fp8;
    for (int i = 0; i < 256; ++i) {
        if ((i & 127) == 127 || i == 128) continue;
        if (encode(decode(i)) != i) throw std::runtime_error("FP8 round trip");
    }
    static const Tables t;
    if (encode(1.) != 56 || encode(1.0625) != 56 || encode(1.1875) != 58 ||
        decode(1) != 1./512 || encode(-500.) != 254 || encode(1e-5) != 0 ||
        t.add[56][encode(.0625)] != 56 || t.mul[64][64] != 72 ||
        t.root[72] != 64 || t.div[72][64] != 64)
        throw std::runtime_error("FP8 arithmetic");
    Detector detector{t, 5};
    std::array<Byte, 452*108> x{};
    std::array<Byte, 452> scores{};
    scores.fill(42);
    for (int i = 0; i < 98; ++i)
        if (detector.process(x, scores) || scores[0] != 42) throw std::runtime_error("Bad warmup");
    if (!detector.process(x, scores) || detector.regularized != 1 || detector.constant_scores != 1 ||
        std::ranges::any_of(scores, [](Byte x) { return x != 0; }))
        throw std::runtime_error("Degenerate FP8 line");
}
} // namespace

// CTest 入口。
int main() try {
    check_layout();
    check_fp8();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
