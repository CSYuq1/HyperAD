# Tracy 检测器版本

带埋点的源文件与原实现并排，文件名以 _tracy 结尾。ERX 的模板定义在对应的 _tracy.hpp，动态实现和显式实例化在 _tracy.cpp。RX 只替换评分器实现，复用同一份接口声明。两套实现分别链接。改动算法时需核对带埋点的副本。

## 一键启动

CLion 选择 **ERX Run**，直接点击运行。默认打印 Beach 的函数耗时，单位微秒。需要调整时只改 `scripts/benchmarks/erx_run.sh` 顶部的 mode、dataset、lines、repeats。latency 和 tracy 使用当前构建的 ERX_DIM，throughput 使用全部八种维度，syscall 默认使用 5 和 20 维。下方是保留的专项入口。

CLion 选择 **ERX Tracy**，或在仓库根目录执行 `scripts/benchmarks/erx_tracy.sh`。默认使用 Beach 前 512 行、固定维 Eigen 和一次回放。优先复用 cmake-build-llvm 的 ERX_DIM，可用 --build-dir 指定其他已配置目录。启动后 60 秒内用 Tracy 连接 127.0.0.1。

```bash
scripts/benchmarks/erx_tracy.sh --dataset AVIRIS-NG
scripts/benchmarks/erx_tracy.sh --dataset all --target erx_percentiles --repeats 3
```

--lines full 使用完整场景。all 模式下每个场景独立启动，使用 Tracy 时需分别连接。结果位于 results/erx/，临时扫描文件自动清理。Tracy 时间线需要在图形端保存。

## 在 HyperAD 根工程启用

本机已有 Tracy 源码包，CLion 重新加载根工程后即可选择分析目标。普通构建默认跳过分析目标。新环境可以在 CMake options 显式启用以下选项，首次配置会下载校验过的 Tracy 0.15.0。关闭分析目标用 -DHYPERAD_ENABLE_TRACY=OFF。

```
-DHYPERAD_ENABLE_TRACY=ON -DERX_DIM=20
```

本机命令行可复用已配置的 build/erx-tracy。首次配置也可执行以下命令。

```bash
cmake -S . -B build/erx-tracy -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ \
  -DHYPERAD_ENABLE_TRACY=ON -DERX_DIM=20 \
  -DFETCHCONTENT_SOURCE_DIR_EIGEN="$PWD/build/native/_deps/eigen-src"
cmake --build build/erx-tracy --target hyperad_tracy erx_convert_scan -j4
cd build/erx-tracy
test -f Beach.bin || ./erx_convert_scan ../../data/beach_dataset/beach_hsi.npy Beach.bin --dims 20 --normalise --buffer 99 --lines 512
./erx_percentiles Beach.bin stats 1
./erx_eigen_tracy Beach.bin timeline 1
```

CLion 回放参数可填 Beach.bin timeline 1，工作目录选项目的 build/erx-tracy。输入维度要与 ERX_DIM 一致。第二个参数是输出前缀，重复运行会覆盖同名结果。Tracy 0.15.0 图形端需在启动后 60 秒内连接本机。仅做无界面验证时可设置 HYPERAD_TRACY_NO_WAIT=1 跳过等待。

- erx_eigen_tracy 和 erx_eigen_runtime_tracy 分别调用固定维和动态 Eigen 实现。
- erx_manual_tracy 和 erx_manual_runtime_tracy 分别调用固定维和动态手写实现。
- rx_threshold_tracy 复用 RX 合成回放，参数为波段数和行宽，例如 8 32。
- erx_percentiles 单独汇总固定维 Eigen 各阶段的 P50、P95、P99，summary.csv 单位微秒，rows.csv 单位纳秒。预热排除，父阶段包括子阶段。逐像素探针会显著影响绝对延迟。

Eigen 内部埋点由 `cmake/dependencies/InstrumentEigenTracy.cmake` 写入构建树的私有副本。按行记录 projection、scaleAndAddTo、generic_product_impl::run、sparse_time_dense_product 和 sparse_time_dense_product_impl::run，按像素记录 runCol 与 runColImpl。只覆盖已标记的调用层。Eigen 源码结构变化导致定位失败时配置会停止。普通配置不加载这些规则。
