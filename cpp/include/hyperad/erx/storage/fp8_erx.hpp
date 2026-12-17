// Beach 单线程 ERX 的严格逐算子 E4M3FN 实验接口。
#pragma once
#include "hyperad/erx/storage/fp8.hpp"
#include <cstddef>
#include <span>
#include <vector>

namespace hyperad::fp8 {
class Detector {
public:
    // 0 表示 full，使用原始 108 波段；其它维度采用 seed 23。
    Detector(const Tables& tables, int dimension);
    // 第 99 行开始写出标准化分数。输入、输出均为 E4M3FN 位模式。
    bool process(std::span<const Byte> input, std::span<Byte> output);
    std::size_t retries = 0, regularized = 0, constant_scores = 0;
    Byte max_loading = 0;

private:
    using Row = std::array<Byte, 452>;
    struct Term { int band; Byte weight; };
    const Tables& op;
    int d, seen = 0;
    std::vector<std::vector<Term>> weights;
    std::vector<Row> projected, work;
    std::vector<Byte> mean, cov, factor;
    const Byte momentum = encode(.1), mean_scale = encode(512. / 452), cov_scale = encode(512. / 451);

    // 归约、背景更新、Cholesky 分解和白化均只读写八位数值。
    Byte reduce(const Row& row, Byte scale) const;
    void update();
    bool cholesky(Byte loading);
    void score(std::span<Byte> output);
};
} // namespace hyperad::fp8
