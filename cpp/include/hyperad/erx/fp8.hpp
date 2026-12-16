// E4M3FN 编解码与八位查表 ALU。宽浮点只用于离线编码和建表。
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace hyperad::fp8 {
using Byte = std::uint8_t;

// 有限值表，包含次正规数。符号位单独处理。
inline const auto levels = [] {
    std::array<double, 127> values{};
    for (int i = 0; i < 127; ++i)
        values[i] = i < 8 ? i / 512. : std::ldexp(8 + i % 8, i / 8 - 10);
    return values;
}();

// 最近偶数舍入，超范围饱和到 ±448，零统一编码为 0。
inline Byte encode(double x) {
    if (!std::isfinite(x)) throw std::domain_error("Nonfinite FP8 input");
    const auto a = std::abs(x);
    auto i = std::lower_bound(levels.begin(), levels.end(), a) - levels.begin();
    if (i == 127) i = 126;
    else if (i > 0) {
        const double mid = (levels[i - 1] + levels[i]) * .5;
        if (a < mid || (a == mid && i % 2)) --i;
    }
    return static_cast<Byte>(i | (x < 0 && i ? 128 : 0));
}

// 离线解释字节，拒绝保留的 NaN 编码。
inline double decode(Byte x) {
    return (x & 128 ? -1 : 1) * levels.at(x & 127);
}

struct Tables {
    Byte add[256][256]{}, mul[256][256]{}, div[256][256]{}, average[256][256]{}, root[256]{};

    // 每个表项都是一次独立舍入的八位运算，平均值采用二元融合平均。
    Tables() {
        for (int i = 0; i < 256; ++i) {
            if ((i & 127) == 127) continue;
            const double x = decode(i);
            if (x >= 0) root[i] = encode(std::sqrt(x));
            for (int j = 0; j < 256; ++j) {
                if ((j & 127) == 127) continue;
                const double y = decode(j);
                add[i][j] = encode(x + y);
                mul[i][j] = encode(x * y);
                average[i][j] = encode((x + y) * .5);
                if (y) div[i][j] = encode(x / y);
            }
        }
    }
};
} // namespace hyperad::fp8
