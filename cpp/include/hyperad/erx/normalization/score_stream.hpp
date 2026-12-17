// B16 固定流水线的互斥分数校准策略。复用原始 B16 的事件格式。
#pragma once
#include "hyperad/erx/background/ema.hpp"
#include "hyperad/erx/erx_config.hpp"
#include <memory>
#include <span>
namespace hyperad::detail {
enum class Calibration { row, raw, mad, trimmed, temporal, quantile, spatial };
class ScoreStream {
    struct State;
    std::unique_ptr<State> state_;

  public:
    ScoreStream(ErxConfig, std::span<const double> weights, std::span<const double> history, Calibration);
    ~ScoreStream();
    // 每个实例只运行一次。历史区不出分，探针按线程再按行存储。
    void run(std::span<const double>, std::span<double>, Probe = Probe::off, std::span<Trace> = {});
};
} // namespace hyperad::detail
