#include "hyperad/benchmarks/erx/fixed_erx_baseline.hpp"

// 保留原基准的三个独立编译实例，其余维数由回放目标按需实例化。
template class hyperad::baseline::Erx<1>;
template class hyperad::baseline::Erx<3>;
template class hyperad::baseline::Erx<5>;
