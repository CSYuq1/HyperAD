# HyperAD 项目约定

本文件适用于整个仓库。修改前检查 Git 状态并保留已有工作。目录按代码的使用者和构建目标划分。

## C++ 文件放在哪里

| 内容 | 位置 | 边界 |
| --- | --- | --- |
| ERX 检测器、RX 评分器 | `cpp/src/{erx,rx}/` 与 `cpp/include/hyperad/{erx,rx}/` | 按算法组织生产实现和手写 baseline，由测试和测速程序调用。 |
| C++ 正确性测试 | `cpp/src/tests/{erx,rx}/`，需要共享声明时使用 `cpp/include/hyperad/tests/` | 检查算法输出和边界行为。CTest 直接调用 C++，不依赖 Python 或测速目标。 |
| C++ 性能测量 | `cpp/src/benchmarks/{erx,rx}/` 与 `cpp/include/hyperad/benchmarks/{erx,rx}/` | 只负责性能实验的输入回放、预热、计时和指标输出。算法实现、正确性测试与共用测试数据生成各归自己的目录。 |
| 合成实验输入 | `cpp/src/fixtures/` 与 `cpp/include/hyperad/fixtures/` | 放正确性测试和测速共同使用的输入生成逻辑。 |
| 数据格式转换 | `cpp/src/io/`，需要共享声明时使用 `cpp/include/hyperad/io/` | 独立的 C++ 工具负责把外部栅格转为项目回放格式。 |
| Python 对照与实验汇总 | `python/test_speed/` | 按需生成 Python 参考分数、运行跨语言对照并汇总 CSV。 |
| 生成物与实验产物 | 用户选择的构建目录、`results/<主题>/` | CMake 生成的源码、对象和二进制归构建树。一次实验的汇总 CSV 归结果目录，共享数据归根目录 `data/`。 |

仓库维护的所有 C++ 实现（.cpp）统一放在 `cpp/src/` 下，所有头文件（.hpp）统一放在 `cpp/include/` 下，包括测试和私有头文件。按职责新增文件。同一算法的运行参数（如投影维数）使用配置或模板表达，显式实例化集中维护。仅当一个主题有独立职责时再建子目录。

## 头文件与构建依赖

- 保持项目已有的 `.hpp`、`.cpp` 后缀。跨编译单元的声明放在头文件，非内联定义放在实现文件。模板定义留在实例化点可见的位置。
- 头文件可独立包含，直接包含自身使用的声明。实现文件包含对应的接口头文件。算法层不依赖测试、测速或数据生成代码。测试和测速可以各自依赖算法与共用实验输入。
- 构建类型由用户在 CLion profile 或命令行选择。仓库不提供 `CMakePresets.json`，也不设置默认 `CMAKE_BUILD_TYPE`。
- 根目录 `CMakeLists.txt` 统一管理项目版本、C++ 标准、库目标、第三方依赖版本和公共构建选项。`cpp/CMakeLists.txt` 仅组织子目录，子目录通过 `target_link_libraries` 声明依赖，不重复设置标准、依赖版本或全局包含目录。`cpp/src/tests/CMakeLists.txt` 注册 CTest，`cpp/src/benchmarks/CMakeLists.txt` 管理按需构建的测速程序。测试和测速的入口由 CMake 生成。
- 移动文件时同步更新包含路径、CMake 源清单、脚本的根目录定位及 README 命令。用受影响目标和实际回放验证。

以上目录名称是 HyperAD 的项目约定。接口与实现分离、头文件自包含和显式依赖遵循 [C++ Core Guidelines 的 Source files 章节](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#S-source)。
