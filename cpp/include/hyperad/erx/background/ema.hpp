// 单次 D20 流回放。构造时用前 buffer_len-1 行建模，run 只接收有效行。
#pragma once
#include "hyperad/erx/erx_config.hpp"
#include <array>
#include <memory>
#include <span>
namespace hyperad::detail {
enum class Policy { A, B, C, D, E };
enum class Probe { off, latency, stages };
enum class Point {
    wait,
    active,
    projected,
    local,
    merge,
    stats,
    updated,
    factored,
    solve,
    prepared,
    solved,
    done,
    joined,
    normalize,
    finish,
    count
};
struct alignas(64) Trace {
    std::array<long long, static_cast<int>(Point::count)> ns{};
};
class EmaStream {
    struct State;
    std::unique_ptr<State> state_;

  public:
    EmaStream(ErxConfig, std::span<const double> weights, std::span<const double> initial, Policy,
              int interval);
    ~EmaStream();
    // 时间戳按线程再按行存放。每个实例只消费一批有效行。
    void run(std::span<const double>, std::span<double>, Probe = Probe::off, std::span<Trace> = {});
};
} // namespace hyperad::detail
