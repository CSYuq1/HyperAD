// 将输入配置中的有效维数映射到对应的固定维数手写 ERX 回放实例。

#include "hyperad/benchmarks/erx/erx_line_replay.hpp"
#include "hyperad/erx/erx_baseline.hpp"

#include <array>
#include <utility>

namespace hyperad::benchmark {
namespace {

// 将表的第 I 项绑定到 I + 1 维的手写基准。
template<std::size_t... I>
constexpr auto fixed_entries(std::index_sequence<I...>) {
    return std::array{&replay<baseline::Erx<I + 1>>...};
}

}  // namespace

// 启动时根据配置选择入口，同一条流的后续行复用同一检测器。
// config 决定维数，weights 提供各分量权重，buffers 引用待回放的整批输入和输出。
void replay_fixed(ErxConfig config, std::span<const double> weights, ReplayBuffers buffers) {
    static constexpr auto entries = fixed_entries(std::make_index_sequence<200>{});  // 按维数减一索引的回放函数表，每项对应一个固定维数版本。
    const auto dims = config.projection_dims.value_or(config.bands);  // 用于计算均值和协方差的有效维数。
    if (dims == 0 || dims > entries.size())
        throw std::invalid_argument("Fixed replay supports effective dimensions 1..200");
    entries[dims - 1](config, weights, buffers);
}

}  // namespace hyperad::benchmark
