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
- 移动文件时同步更新包含路径、CMake 源清单、脚本的根目录定位及 README 命令。用受影响目标和实际回放验证。

以上目录名称是 HyperAD 的项目约定。接口与实现分离、头文件自包含和显式依赖遵循 [C++ Core Guidelines 的 Source files 章节](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#S-source)。

## Modern CMake 工程组织规范

### 1. 核心原则

项目采用 Modern Target-Based CMake，以可读性、可维护性、可复现性和构建行为的可预测性为主要目标。

遵循以下设计原则：

- KISS：保持简单，避免不必要的复杂性。
- SRP：单一职责原则。
- YAGNI：不提前实现当前没有需求的功能。
- 显式优于隐式。
- 可读性优先于代码行数和过度复用。
- 构建语义一致性优先于形式上的现代化。
- CMake 是项目的构建基础设施，而不是独立的软件架构。

### 2. 目录组织

推荐采用以下目录结构，并根据实际项目规模调整：

```text
Project/
├── AGENTS.md
├── CMakeLists.txt
├── CMakePresets.json
├── cmake/
│   ├── ProjectOptions.cmake
│   ├── Dependencies.cmake
│   ├── dependencies/
│   │   ├── Eigen.cmake
│   │   └── Tracy.cmake
│   └── toolchains/
├── cpp/
│   ├── CMakeLists.txt
│   ├── include/
│   ├── src/
│   │   ├── erx/
│   │   │   ├── CMakeLists.txt
│   │   │   └── ...
│   │   └── rx/
│   │       ├── CMakeLists.txt
│   │       └── ...
│   ├── tests/
│   │   └── CMakeLists.txt
│   └── benchmarks/
│       └── CMakeLists.txt
└── build/
```

不强制创建所有目录。只有存在实际职责和足够的构建逻辑时，才创建对应模块。

### 3. 顶层 CMakeLists.txt

顶层 CMakeLists.txt 应当作为整个构建系统的入口，类似于程序的 main() 函数。

只负责：

- 声明 CMake 最低版本。
- 声明项目名称、版本和语言。
- 加载项目级构建选项。
- 初始化公共依赖。
- 初始化测试基础设施。
- 组织各个源码子目录。

原则上控制在 20～50 行有效代码以内，但不将行数作为硬性指标。

推荐形式：

```cmake
cmake_minimum_required(VERSION 3.25)

project(HyperAD VERSION 0.1.0 LANGUAGES CXX)

include(cmake/ProjectOptions.cmake)
include(cmake/Dependencies.cmake)

if(BUILD_TESTING)
    enable_testing()
endif()

add_subdirectory(cpp)
```

禁止将复杂的依赖下载、算法目标定义、性能分析配置和大量条件判断堆积在顶层文件中。

### 4. 子目录与 Target 的组织

遵循就近定义原则。

一个模块的 Target 应尽量定义在该模块所在目录的 CMakeLists.txt 中，而不是集中定义在远离源码的全局文件中。

例如，ERX 算法库应由 cpp/src/erx/CMakeLists.txt 管理：

```cmake
add_library(hyperad_erx STATIC EXCLUDE_FROM_ALL
    eigen_erx_detector.cpp
    fixed_erx_baseline.cpp
    runtime_erx_baseline.cpp
)

add_library(HyperAD::ERX ALIAS hyperad_erx)

target_link_libraries(hyperad_erx PUBLIC
    HyperAD::Headers
    Eigen3::Eigen
    HyperAD::Native
)
```

父目录只负责组织子模块：

```cmake
add_subdirectory(src/erx)
add_subdirectory(src/rx)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()

if(HYPERAD_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()
```

模块划分应与源代码的逻辑职责一致。

禁止为了缩短文件而随意拆分，也不应为每个源文件创建独立的 CMakeLists.txt。

### 5. cmake/ 目录的职责

cmake/ 目录用于存放不直接对应某个源码模块的公共构建逻辑，包括：

- 第三方依赖管理。
- 项目公共构建选项。
- 编译器及工具链配置。
- 性能分析工具集成。
- 可复用的构建辅助逻辑。

不同文件应拥有明确、单一的职责。

例如：

| 文件 | 职责 |
|---|---|
| ProjectOptions.cmake | 项目级构建选项 |
| Dependencies.cmake | 第三方依赖入口 |
| Eigen.cmake | Eigen 版本和获取方式 |
| Tracy.cmake | Tracy 集成与配置 |

简单依赖可以直接写在 Dependencies.cmake 中，只有复杂依赖才需要独立文件。

不应将 cmake/ 变成另一个集中堆放所有构建逻辑的目录。

### 6. 使用 Modern Target-Based CMake

优先使用：

```cmake
target_sources()
target_include_directories()
target_compile_features()
target_compile_options()
target_compile_definitions()
target_link_libraries()
target_link_options()
```

避免使用具有全局或目录级副作用的命令：

```cmake
include_directories()
link_directories()
link_libraries()
add_definitions()
add_compile_options()
```

除非存在明确且合理的项目级需求，否则不得直接修改：

```cmake
CMAKE_CXX_FLAGS
CMAKE_C_FLAGS
CMAKE_EXE_LINKER_FLAGS
```

每个 Target 应明确声明自身的构建要求，不依赖难以追踪的隐式全局状态。

### 7. Target 依赖与作用域

正确使用 PRIVATE、PUBLIC 和 INTERFACE。

- PRIVATE：仅当前 Target 使用。
- PUBLIC：当前 Target 及其使用者均需要。
- INTERFACE：仅向使用者传递构建要求。

默认优先使用 PRIVATE，根据真实接口需求选择 PUBLIC 或 INTERFACE。

使用命名空间统一公共 Target 的名称，例如：

```cmake
HyperAD::Headers
HyperAD::Native
HyperAD::ERX
HyperAD::RX
Eigen3::Eigen
Tracy::TracyClient
```

内部 Target 使用统一的小写 snake_case 命名，例如：

```cmake
hyperad_erx
hyperad_rx
hyperad_headers
```

不得仅为了形式统一而修改已有的外部 Target 接口。

### 8. 控制抽象复杂度

优先使用 CMake 原生命令。

禁止为了消除少量重复代码而引入：

- 不必要的自定义函数和宏。
- 动态变量名。
- 多层间接调用。
- 复杂的生成器表达式。
- 隐式 Target 注册机制。
- 自动扫描和自动生成大量 Target 的框架。
- 难以追踪的全局变量和属性。

只有当重复逻辑具有稳定语义、明确接口，且封装确实能够降低维护成本时，才允许引入辅助函数。

优先使用显式源文件列表，避免使用递归 GLOB 隐式收集源码。

保证普通 C++ 开发者无需深入学习 CMake 元编程，即可理解构建系统。

### 9. 构建配置与构建逻辑分离

使用 CMakePresets.json 管理共享构建配置，包括：

- 编译器选择。
- 构建类型。
- 测试开关。
- Benchmark 开关。
- Profiling 开关。
- 实验参数。
- 构建目录。
- 用户可选的优化策略。

例如：

```text
debug
release
gcc-release
clang-release
erx-benchmark
erx-tracy
erx-perf
asan
```

Preset 描述如何构建项目，CMakeLists.txt 描述项目由什么组成。

禁止在 CMakeLists.txt 中硬编码用户的本地编译器路径、主目录或特定机器的文件路径。

本机专用配置使用 CMakeUserPresets.json。

不同编译器、构建类型和实验环境应尽量使用独立的构建目录。

### 10. 第三方依赖管理

第三方依赖应集中管理，并满足以下要求：

- 固定依赖版本、Git commit 或归档文件校验值。
- 优先使用依赖提供的标准命名空间 Target。
- 优先复用已有且符合要求的本地依赖。
- 避免不必要的网络访问。
- 不擅自升级第三方依赖。
- 不直接修改第三方依赖源码。
- 不将本项目专用编译选项意外传播至第三方依赖。
- 不构建当前项目不需要的第三方测试、示例和工具。

可选依赖应由对应功能开关控制，未启用相关功能时，不应进行无意义的下载或构建。

### 11. 性能敏感项目的特殊约束

对于算法研究、低延迟系统和性能优化项目，必须确保构建系统不会引入不可控的实验变量。

未经明确授权，不得修改：

- 优化等级。
- CPU ISA 和 SIMD 指令集。
- -march、-mtune 参数。
- LTO/IPO 策略。
- 浮点运算语义。
- Eigen 向量化配置。
- 内存对齐要求。
- 调试符号和栈展开策略。
- Tracy 等性能探针的行为。
- 编译器和第三方依赖版本。

普通构建、正确性测试、Benchmark 和 Profiling 构建之间应保持明确的边界。

尤其应保证：

- Tracy 插桩不污染普通性能测量。
- 修改过的 Eigen 头文件不覆盖原始依赖。
- 所有生成文件和插桩文件位于构建目录。
- 不同实验之间的编译参数差异是明确、可追踪的。
- 公共编译配置仅传播给实际需要的 Target。

### 12. 代码风格与可读性

- 使用小写 CMake 命令。
- 使用统一的 4 空格缩进。
- 使用 gersemi 进行格式化。
- 项目级变量使用带项目前缀的大写命名。
- 局部辅助变量使用小写 snake_case。
- 长参数列表采用合理的多行排列。
- 优先使用简单条件和适当的提前返回，减少无意义的嵌套。
- 注释解释设计原因、约束和特殊行为，而不是复述代码。
- 删除无效代码、过时注释和未使用的变量。
- 保持文件内部的声明顺序具有逻辑一致性。

### 13. 重构与验证流程

修改 CMake 构建系统之前：

1. 阅读项目现有的 CMakeLists.txt、cmake/、Presets 和构建脚本。
2. 理解现有 Target 依赖关系。
3. 明确当前构建行为和编译参数。
4. 识别真正导致复杂性的职责混乱、全局状态和不必要抽象。

重构过程中：

- 优先进行最小必要修改。
- 保留现有 Target、构建选项和外部接口。
- 不修改无关的 C++ 算法实现。
- 不随意改变构建默认行为。
- 不擅自升级 CMake 最低版本。

重构完成后：

1. 验证 CMake configure。
2. 验证项目实际编译。
3. 执行正确性测试。
4. 验证 Benchmark 和 Profiling Target。
5. 对比重构前后的 compile_commands.json。
6. 检查实际链接参数和依赖关系。
7. 报告所有非预期差异及未完成的验证。

对于性能敏感项目，构建参数的对比必须在等价实验配置下进行。

### 14. 最终验收标准

一个合格的 CMake 构建系统应满足：

- 阅读顶层 CMakeLists.txt 即可理解整体构建流程。
- 阅读模块 CMakeLists.txt 即可理解该模块的构建要求。
- 查阅 CMakePresets.json 即可理解不同实验配置。
- 查阅 cmake/ 即可理解第三方依赖和公共构建逻辑。
- 修改某个模块时，不需要理解整个构建系统。
- 不存在无明确收益的抽象层。
- 重构不会改变未经授权的构建语义。

最终目标不是构建一个复杂而通用的 CMake 框架，而是构建一个简单、透明、可维护、可验证的工程构建系统。
