# ERX 缓存实验

## 在 CLion 里运行

从项目根目录打开 HyperAD，在设置 → 构建、执行、部署 → CMake 中启用一次 `erx-cache`，重新加载 CMake。选择这个配置，在运行配置的 **ERX 缓存实验** 文件夹中点击运行。若 CLion 没有显示文件夹，可按下面的运行配置名查找。测速需要 Linux、OpenMP 和本机的 Beach D20 回放文件。正确性验证不需要数据文件。

| 运行配置 | CMake 目标和源码 | 两个路径之后的默认实参 |
| --- | --- | --- |
| erx_cache_window | [erx_cache_window](../cpp/src/benchmarks/erx/cache/erx_cache_window.cpp) | 无，轮换所有窗口 |
| erx_hot_smt | [erx_hot_smt](../cpp/src/benchmarks/erx/cache/erx_hot_smt.cpp) | `8 6` |
| erx_owner | [erx_owner](../cpp/src/benchmarks/erx/cache/erx_owner.cpp) | `owner hot` |
| erx_rotate | 同一个 erx_owner | `rotate hot` |
| erx_cache_validation | [erx_cache_validation](../cpp/src/tests/erx/cache/cache_validation.cpp) | 不需要任何参数 |

前三个可执行程序的前两个参数依次是输入文件和输出目录。共享的 [.run 配置](../.run/) 已填写 `build/erx-trials/d20.bin` 和 `build/presets/erx-cache/clion/<运行配置名>/`。每轮无探针回放结束时控制台打印配置、维数、轮次、微秒/行和行/秒。重复点击会刷新该配置的输出，保留历史时请使用不同输出目录。

在 [cache_pipeline.hpp](../cpp/include/hyperad/erx/cache/cache_pipeline.hpp) 中，`HotPipeline::run` 运行跨行双缓冲，`HotPipeline::owned` 运行同组八核的投影、归并和评分。两者共享 AOT D20、局部统计、EMA、Cholesky 和融合中心化计算。在头文件的 `AotPixelD20::apply` 调用处检查投影，在 [cache_pipeline.cpp](../cpp/src/erx/cache/cache_pipeline.cpp) 的 `center_transpose`、`summarize`、`update` 和 `factorize` 中检查评分准备过程。

## 修改实验参数

- 窗口扫描先预热 512 行再回放 3072 行。默认扫描 1、2、4、8、12、16、32、64、128、256、512、3072 行和 -8 地址对照。-8 将相同的 8 行复制到 3072 个行地址。结果在 rates.csv 和 stages.csv。只测一个窗口可追加整数参数，或沿用原来的 WINDOW 环境变量。单窗口跑 16 轮无探针回放。
- 热缓存 SMT 预热 512 行，循环使用 8 行。支持 6+2、5+3、4+4、8+1 至 8+8，参数分开写。OpenMP 先分评分线程，再分投影线程。默认 `8 6` 给评分线程分配 CPU 8、9、11、12、13、15，投影线程使用 0 至 7。切换配比时同步修改 OMP_PLACES，确保顺序符合实验目的。
- Owner 第三个参数可选 owner、rotate、6+2、5+3、4+4。第四个参数 hot 使用 8 行窗口，full 使用完整场景，按回放文件头预热 98 行，再计时 2974 行。切换完整场景可将末尾改为 `owner full`。默认八核顺序为 4、5、6、7、0、1、2、3。
- 热缓存 SMT 和 Owner 都保存 rates、latency、events、cpus、scores。latency 是纳秒，scores 为末轮 FP64 数组。SMT 的 events 每行依次记录生产组与评分组的等待、组工作区间、组长完成自身工作至发布的时间。Owner 的 events 每行对应一个线程，按回放轮次、行、线程顺序排列，列按 HotEvent 定义。设置 PROFILE_HOT 或 PROFILE_OWNER 可分别切换成 16 轮无探针采样路径。

## 构建入口和复现

新目标只由 [ErxCacheExperiments.cmake](../cmake/ErxCacheExperiments.cmake) 加载。它在根项目完成依赖配置后引入 [测速目标](../cpp/src/benchmarks/erx/cache/CacheBenchmarks.cmake) 和 [验证目标](../cpp/src/tests/erx/cache/CacheValidation.cmake)。已有构建配置保持原样。

本机 CMakeUserPresets.json 是 Git 忽略的本机文件。换工作目录时，可在 CLion 新建一个 Release 配置，选 Clang 和 Ninja，构建目录用 build/presets/erx-cache，按下方等价命令设置选项。也可以直接从项目根运行以下命令。若已有本地 Eigen 源码，可以追加 `-DFETCHCONTENT_SOURCE_DIR_EIGEN="$PWD/build/native/_deps/eigen-src"`，本机预设已指定这个路径。

```bash
b=build/presets/erx-cache
cmake --preset release -B "$b" -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_PROJECT_HyperAD_INCLUDE="$PWD/cmake/ErxCacheExperiments.cmake" \
    -DHYPERAD_ERX_ENABLE_TRIALS=ON -DHYPERAD_BUILD_BENCHMARKS=ON -DBUILD_TESTING=ON
cmake --build "$b" -j 3 --target erx_cache_window erx_hot_smt erx_owner erx_cache_validation
ctest --test-dir "$b" -R '^erx_cache_parity$' --output-on-failure
```

需要重新生成输入时见 [D20 数据生成步骤](erx_prefetch.md)。本机预设与默认输入分别复用了 build/native 和 build/erx-trials 中的文件。清空整个 build 前需考虑这两项依赖。
