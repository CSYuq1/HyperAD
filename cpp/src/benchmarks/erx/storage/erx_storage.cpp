// 只改变回放输入的存储精度，按行恢复 double 后进入原始单线程 Eigen。
#include "hyperad/benchmarks/erx/trial.hpp"
#include "hyperad/erx/storage/compact_scan.hpp"
#include "hyperad/erx/eigen_erx_detector.hpp"
#include <Eigen/SparseCore>
#include <algorithm>
#include <cstdint>
#include <string_view>
#include <iostream>
#include <span>
#include <vector>

using hyperad::benchmarks::Trial;

// 离线编码移出计时，回放时只读压缩数据并复用一行解码空间。
template<class Detector, class T>
void compact(const Trial& trial, const char* name) {
    hyperad::detail::CompactScan<T> packed{trial.scan, trial.config.bands, trial.stride * trial.warmup};
    std::vector<double> line(trial.stride);
    trial.run<Detector>(name, [&](std::size_t i) {
        packed.decode(i, line);
        return std::span<const double>{line};
    });
}

// 用同一份 Eigen 稀疏权重离线生成投影数据，随后走已有 ERX 直通接口。
void preproject(Trial& trial) {
    using Dense = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const auto dims = *trial.config.projection_dims;
    const auto bands = trial.config.bands;
    const auto pixels = trial.config.pixels;
    if (dims > bands) throw std::invalid_argument("Expected a dimension reduction");
    const Eigen::SparseMatrix<double, Eigen::RowMajor> matrix =
        Eigen::Map<const Dense>(trial.weights.data(), dims, bands).sparseView();
    Eigen::MatrixXd projected(dims, pixels);
    for (std::size_t i = 0; i < trial.lines; ++i) {
        projected.noalias() = matrix * Eigen::Map<const Eigen::MatrixXd>(trial.row(i).data(), bands, pixels);
        // 降维后原地回填不会覆盖尚未投影的行。
        std::copy_n(projected.data(), projected.size(), trial.scan.data() + i * dims * pixels);
    }
    trial.weights.clear();
    trial.config.projection_dims.reset();
    trial.config.bands = dims;
    trial.stride = dims * pixels;
    trial.scan.resize(trial.lines * trial.stride);
}

// 每个维数均保留同维度 FP64 对照。
template<class Detector>
void compare(const Trial& trial) {
    trial.run<Detector>("fp64");
    compact<Detector, float>(trial, "fp32");
    compact<Detector, Eigen::half>(trial, "fp16");
    compact<Detector, std::uint8_t>(trial, "uint8");
}

// 从输入头选择静态维度，与现有吞吐量基线一致。
int main(int argc, char** argv) try {
    using hyperad::detail::FixedEigenErx;
    const bool projected = argc == 4 && std::string_view{argv[3]} == "--projected";
    Trial trial{argc - projected, argv};
    if (projected) {
        preproject(trial);
        compare<hyperad::Erx<>>(trial);
        return 0;
    }
    switch (*trial.config.projection_dims) {
        case 20: compare<FixedEigenErx<20>>(trial); break;
        case 40: compare<FixedEigenErx<40>>(trial); break;
        case 80: compare<FixedEigenErx<80>>(trial); break;
        default: throw std::invalid_argument("Expected D20, D40 or D80");
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
