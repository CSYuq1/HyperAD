# HyperAD 项目约定

本文件适用于整个仓库。修改前检查 Git 状态并保留已有工作。目录按代码的使用者和构建目标划分。

## C++ 文件放在哪里

| 内容 | 位置 | 边界 |
| --- | --- | --- |
| ERX 检测器、RX 评分器 | `cpp/src/{erx,rx}/` 与 `cpp/include/hyperad/{erx,rx}/` | 实现放在 src，头文件在 include 按相同主题组织。 |
| 手写对照、回放与性能测量 | `cpp/src/benchmarks/{erx,rx}/` 与 `cpp/include/hyperad/benchmarks/{erx,rx}/` | 文件名体现算法和职责，如 `rx_decision_validation.cpp`。手写对照使用 `baseline` 后缀。 |
| 测试入口与结果汇总 | `python/test_speed/` | 由 CTest 注册可直接运行的测试，Python 负责 ERX 参考分数和 CSV。测试入口由 CMake 生成，项目源码只定义测试函数。 |
| 生成物与实验产物 | 用户选择的构建目录、`results/<主题>/` | CMake 生成的源码、对象和二进制归构建树。一次实验的汇总 CSV 归结果目录，共享数据归根目录 `data/`。 |

仓库维护的所有 C++ 实现（.cpp）统一放在 `cpp/src/` 下，所有头文件（.hpp）统一放在 `cpp/include/` 下，包括测试和私有头文件。按职责新增文件。同一算法的运行参数（如投影维数）使用配置或模板表达，显式实例化集中维护。仅当一个主题有独立职责时再建子目录。

## 头文件与构建依赖

- 保持项目已有的 `.hpp`、`.cpp` 后缀。跨编译单元的声明放在头文件，非内联定义放在实现文件。模板定义留在实例化点可见的位置。
- 头文件可独立包含，直接包含自身使用的声明。实现文件包含对应的接口头文件。公共头文件不得引入基准私有头文件。
- 构建类型由用户在 CLion profile 或命令行选择。仓库不提供 `CMakePresets.json`，也不设置默认 `CMAKE_BUILD_TYPE`。
- 根 CMake 管理项目和依赖，`cpp/CMakeLists.txt` 管理 C++ 语言要求。`cpp/src/benchmarks/CMakeLists.txt` 注册现有 CTest，`erx/throughput/CMakeLists.txt` 管理按需构建的吞吐量实验目标。
- 移动文件时同步更新包含路径、CMake 源清单、脚本的根目录定位及 README 命令。用受影响目标和实际回放验证。

以上目录名称是 HyperAD 的项目约定。接口与实现分离、头文件自包含和显式依赖遵循 [C++ Core Guidelines 的 Source files 章节](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#S-source)。
