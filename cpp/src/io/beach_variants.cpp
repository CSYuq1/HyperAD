// 从原始 Beach FP32 生成独立 BIL 和原始轴顺序的 E4M3FN 文件。
#include "hyperad/io/beach.hpp"
#include "hyperad/erx/storage/fp8.hpp"
#include <filesystem>
#include <iostream>

// 两个文件分别从原始值生成，布局实验与量化实验互不叠加。
int main(int argc, char** argv) try {
    using namespace hyperad::beach;
    if (argc != 2) throw std::invalid_argument("Usage: erx_beach_variants beach_hsi.npy");
    const std::filesystem::path source{argv[1]};
    const auto folder = source.parent_path();
    const auto x = read<float>(source, original);
    std::vector<float> y(x.size());
    std::vector<std::uint8_t> q(x.size());
    for (std::size_t p = 0; p < pixels; ++p)
        for (std::size_t l = 0; l < lines; ++l)
            for (std::size_t b = 0; b < bands; ++b) {
                const auto i = (p * lines + l) * bands + b;
                y[l * stride + b * pixels + p] = x[i];
                q[i] = hyperad::fp8::encode(x[i]);
            }
    write(folder / "beach_hsi_bil.npy", bil, y);
    write(folder / "beach_hsi_fp8_e4m3fn.npy", original, q);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
