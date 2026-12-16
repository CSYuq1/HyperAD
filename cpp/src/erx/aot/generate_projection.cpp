// 将现有 Beach 108 波段、D20、seed 23 的稀疏投影展开为固定偏移的 C++ 表达式。
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
// 从 erx_convert_scan 的权重冻结，带符号的 1-based 波段号，0 为行尾填充。
// 固定实际抽样结果，避免标准库随机分布实现差异改变投影矩阵。
constexpr int bands[20][17] = {
    {6, -16, -39, -60, 62, -66, -79, 80, -82, -84, -99, 101},
    {5, 26, 41, 52, 61, 69, -96},
    {5, 25, -30, -40, -42, 43, 45, 49, 55, -70, -81, 103},
    {-23, -35, -58, -71, -73, -79, -81, -88, -99},
    {-19, 24, -44, -51, 68, 79, -80, 86},
    {-5, -34, 42, -80, -96, 98, -102},
    {-20, 55, 56, 67, -69, -76, 83, -95},
    {13, 14, 27, 32, -40, -43, 53, 91, 96, 106},
    {4, 5, -29, -66, 74, -92, -103},
    {6, 12, 14, -38, 39, -40, 47, 74, 78, -85, -90},
    {7, 13, -20, -22, -23, 37, -50, 61, -84, -98, 102, -108},
    {2, -10, 22, -25, -35, 42, -59, 67, 77, 79, 85},
    {-35, 45, -64, 69, -82},
    {-1, 23, -26, -38, 47, -74, -80, 84, 89, -96, -103, -107, 108},
    {-17, -22, 27, -45, 48, 53, -59, -76, -79},
    {16, 59, -66, 71, 92, 107},
    {6, 18, -25, -27, 41, 43, -49, -55, 87, 88, -91, 95, -98, -105},
    {-10, 11, -38, -41, 55, 58, -61, 76, -98, -100},
    {-2, 5, -20, 22, 37, 64, -86, -91, 101},
    {-2, -9, 11, -14, -32, -43, 47, -71, 73, 75, -78, -79, 85, 86, 91, -96, -99},
};

// 一次生成权重校验表和计算代码。两个累加器按 Eigen SparseDenseProduct 的奇偶顺序求和。
void generate(std::ostream& out) {
    out << R"(// 由 generate_projection.cpp 生成，用于 108 波段 D20 seed 23 的固定投影。
#pragma once
#include <array>
#include <cstddef>

namespace hyperad::detail {
struct AotD20 {
    static constexpr double scale = 0x1.711263a94c6fp-1;
    static constexpr auto weights = [] {
        std::array<double, 20 * 108> w{};
)";
    for (int row = 0; row < 20; ++row) {
        for (int band : bands[row]) {
            if (!band) break;
            out << "        w[" << row * 108 + std::abs(band) - 1 << "] = "
                << (band < 0 ? "-scale" : "scale") << ";\n";
        }
    }
    out << R"(        return w;
    }();

    // 输入与输出均为像素连续排列，各自独占缓冲区。
    static void apply(const double* input, double* output, std::size_t pixels) {
        for (std::size_t p = 0; p < pixels; ++p) {
            const double* x = input + 108 * p;
            double* y = output + 20 * p;
)";
    for (int row = 0; row < 20; ++row) {
        out << "            {\n                double a = 0, b = 0;\n";
        int k = 0;
        for (int band : bands[row]) {
            if (!band) break;
            out << "                " << (k++ % 2 ? 'b' : 'a') << " += "
                << (band < 0 ? "-scale" : "scale") << " * x[" << std::abs(band) - 1 << "];\n";
        }
        out << "                y[" << row << "] = a + b;\n            }\n";
    }
    out << R"(        }
    }
};

// 对照组复用同一份固定表达式，每次只传一个像素，避免跨像素的大步长访存。
struct AotPixelD20 : AotD20 {
    // 保留单像素函数边界，否则 ThinLTO 会重新合并外层循环并生成 gather。
    [[gnu::noinline]] static void pixel(const double* x, double* y) {
        AotD20::apply(x, y, 1);
    }

    static void apply(const double* input, double* output, std::size_t pixels) {
        for (std::size_t p = 0; p < pixels; ++p)
            pixel(input + 108 * p, output + 20 * p);
    }
};
} // namespace hyperad::detail
)";
}
} // namespace

// 构建时写入指定头文件，写入失败时向构建工具返回错误。
int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("Usage: erx_generate_projection OUTPUT.hpp");
        std::ofstream out{argv[1]};
        out.exceptions(std::ios::failbit | std::ios::badbit);
        generate(out);
        out.close();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
