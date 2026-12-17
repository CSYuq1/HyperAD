// B16 汇合实验，每次运行从独立历史区启动。
#pragma once
#include "hyperad/erx/background/ema.hpp"
#include <memory>
#include <span>

namespace hyperad::detail {
enum class Join { tree, last, steal, ring, sleep, spin };
struct alignas(64) JoinTrace {
    long long submit{}, active{}, finish{}, project{}, local{}, merge{}, ema{}, llt{}, center{}, solve{},
        norm{}, normalize{}, start_wait{}, join_wait{}, model_wait{}, dispatch{};
    int blocks{}, parks{};
};
class JoinStream {
    struct State;
    std::unique_ptr<State> state_;

  public:
    JoinStream(ErxConfig, std::span<const double> weights, std::span<const double> history, Join);
    ~JoinStream();
    // 探针按线程、行索引；有效区仅执行一次。
    void run(std::span<const double>, std::span<double>, Probe = Probe::off, std::span<JoinTrace> = {});
};
} // namespace hyperad::detail
