// 以小块转置相邻像素，使同一波段的乘加在连续地址上自动向量化。
#pragma once

#include "aot_d20.hpp"
#include <array>
#include <Eigen/Core>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace hyperad::detail {
template<std::size_t N>
struct AotBlock : AotD20 {
    static_assert(N == 4 || N == 8);
    using Pack = std::array<double, N>;

    // 编译期压缩冻结权重，按原波段顺序展开，不引入运行时索引表。
    template<std::size_t Row>
    static consteval auto indices() {
        std::array<int, 108> bands{};
        std::size_t count = 0;
        for (int i = 0; i < 108; ++i)
            if (weights[Row * 108 + i] != 0) bands[count++] = i;
        return std::pair{bands, count};
    }

    // 每个 lane 独立保留 Eigen 的奇偶双累加顺序。
    template<std::size_t Row, std::size_t... K>
    [[gnu::always_inline]] static inline void project(const Pack* x, Pack& y, std::index_sequence<K...>) {
        constexpr auto bands = indices<Row>().first;
        for (std::size_t lane = 0; lane < N; ++lane) {
            double a = 0, b = 0;
            (((K % 2 ? b : a) += weights[108 * Row + bands[K]] * x[bands[K]][lane]), ...);
            y[lane] = a + b;
        }
    }

    // 输入以 N 个像素为一块，输出反向转置。N=8 时单独处理余下 4 个波段或分量。
    template<std::size_t M, class T>
    [[gnu::noinline]] static void transpose(Pack* packed, T* line) {
        constexpr bool input = std::is_const_v<T>;
        using Vec = Eigen::Matrix<double, N, 1>;
        Eigen::Matrix<double, N, N> tile;
        std::size_t b = 0;
        for (; b + N <= M; b += N) {
            for (std::size_t p = 0; p < N; ++p)
                tile.col(p) = Eigen::Map<const Vec>{input ? line + p * M + b : packed[b + p].data()};
            tile.transposeInPlace();
            for (std::size_t p = 0; p < N; ++p) {
                if constexpr (input) Eigen::Map<Vec>{packed[b + p].data()} = tile.col(p);
                else Eigen::Map<Vec>{line + p * M + b} = tile.col(p);
            }
        }
        for (; b < M; ++b) {
            for (std::size_t p = 0; p < N; ++p) {
                if constexpr (input) packed[b][p] = line[p * M + b];
                else line[p * M + b] = packed[b][p];
            }
        }
    }

    // 在栈上完成输入打包和输出还原，两次转置均包含在行计时内。
    template<std::size_t... Row>
    [[gnu::noinline]] static void block(const double* input, double* output, std::index_sequence<Row...>) {
        alignas(64) Pack x[108], y[20];
        transpose<108>(x, input);
        (project<Row>(x, y[Row], std::make_index_sequence<indices<Row>().second>{}), ...);
        transpose<20>(y, output);
    }

    // 不足一块的尾部复用已验证的逐像素投影。
    static void apply(const double* x, double* y, std::size_t pixels) {
        std::size_t p = 0;
        for (; p + N <= pixels; p += N)
            block(x + p * 108, y + p * 20, std::make_index_sequence<20>{});
        AotPixelD20::apply(x + p * 108, y + p * 20, pixels - p);
    }
};
} // namespace hyperad::detail
