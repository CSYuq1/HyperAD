// 显式实例化 1、3、5 维的手写 ERX 对照检测器，供测试和基准目标链接。

#include "hyperad/erx/erx_baseline.hpp"

// 保留原基准的三个独立编译实例，其余维数由回放目标按需实例化。
template class hyperad::baseline::Erx<1>;
template class hyperad::baseline::Erx<3>;
template class hyperad::baseline::Erx<5>;
