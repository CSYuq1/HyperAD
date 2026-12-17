// Beach BIL 输入的固定 D20 投影，线程按整块分配，保留原始逐像素输出。
#pragma once
#include "hyperad/erx/projection/aot_block.hpp"
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace hyperad::detail {
struct BilProjection : AotD20 {
    static constexpr std::size_t width = 452;

    // 编译时确定各非零项的波段偏移，循环内的像素相邻。
    template<std::size_t N, std::size_t Row, std::size_t... K>
    static inline void project(const double* x, typename AotBlock<N>::Pack& y, std::index_sequence<K...>) {
        constexpr auto bands = AotBlock<N>::template indices<Row>().first;
        for (std::size_t lane = 0; lane < N; ++lane) {
            double a = 0, b = 0;
            (((K % 2 ? b : a) += weights[Row * 108 + bands[K]] * x[width * bands[K] + lane]), ...);
            y[lane] = a + b;
        }
    }

    // 输入无需打包，只转置每块的 20 个输出分量。
    template<std::size_t N, std::size_t... R>
    [[gnu::noinline]] static void block(const double* x, double* y, std::index_sequence<R...>) {
        using Tile = AotBlock<N>;
        alignas(64) typename Tile::Pack out[20];
        (project<N, R>(x, out[R], std::make_index_sequence<Tile::template indices<R>().second>{}), ...);
        Tile::template transpose<20>(out, y);
    }

    // 56 个完整块加最后 4 个像素。每个线程独占输出区间。
    static void apply(const double* x, double* y, std::size_t pixels) {
        if (pixels != width) throw std::invalid_argument("Expected 452 Beach pixels");
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < 452; p += 8) {
            if (p == 448) block<4>(x + p, y + p * 20, std::make_index_sequence<20>{});
            else block<8>(x + p, y + p * 20, std::make_index_sequence<20>{});
        }
    }
};
} // namespace hyperad::detail
