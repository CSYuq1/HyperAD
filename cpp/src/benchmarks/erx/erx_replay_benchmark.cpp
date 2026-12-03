// 读取 ERX 回放输入，运行指定的检测器，并把逐行耗时和分数写给对照脚本。

#include "hyperad/benchmarks/erx/erx_line_replay.hpp"
#include "hyperad/erx/erx_baseline.hpp"
#include "hyperad/erx/eigen_erx_detector.hpp"

#include <fstream>
#include <iostream>
#include <string_view>
#include <vector>
#include <limits>

namespace
{
	// 在构造输入矩阵前检查 rows 行与 cols 列的元素总数，避免维数相乘溢出。
	std::size_t elements(std::size_t rows, std::size_t cols)
	{
		if (rows && cols > std::numeric_limits<std::size_t>::max() / rows)
			throw std::length_error("Replay shape overflow");
		return rows * cols;
	}
}

// 从 Python 测试创建的临时文件读取配置、权重和扫描线，将逐行结果写入另一个文件。
int erx_replay_benchmark(int argc, char* argv[])
{
	try
	{
		// argv[1..3] 依次指定实现、输入文件和结果文件。
		if (argc != 4) throw std::invalid_argument("Usage: erx_replay_benchmark variant scan.bin scores.bin");
		std::ifstream input{argv[2], std::ios::binary}; // 二进制回放输入流，先读文本配置，再读双精度权重与光谱。
		input.exceptions(std::ios::badbit | std::ios::failbit);
		hyperad::ErxConfig config{};  // 由输入文件头填入的配置，驱动三个实现使用相同的参数。
		std::size_t        lines = 0; // 输入文件中连续扫描线的数量。
		std::size_t        dims  = 0; // 文件头中的投影维数，0 表示全波段直通。
		input >> lines >> config.pixels >> config.bands >> dims >> config.buffer_len
			>> config.momentum >> config.normalise_md;
		if (!lines || !config.pixels || !config.bands || input.get() != '\n')
			throw std::invalid_argument("Invalid ERX replay header");
		config.projection_dims    = dims ? std::optional{dims} : std::nullopt;
		const auto          count = elements(lines, config.pixels); // 整个回放的像素总数，也是输出分数个数。
		std::vector<double> weights(elements(dims, config.bands));  // 与 Python 共享的投影矩阵，按输出分量、原始波段排列。
		std::vector<double> scan(elements(count, config.bands));    // 本场景所有扫描线，行内按像素连续存放各波段。
		if (!weights.empty())
			input.read(reinterpret_cast<char*>(weights.data()), weights.size() * sizeof(double));
		input.read(reinterpret_cast<char*>(scan.data()), scan.size() * sizeof(double));

		std::vector<double>                     scores(count, -12345.0); // 各行逐像素输出，哨兵值用于验证预热期间是否发生写入。
		std::vector<double>                     elapsed_us(lines);       // 每条扫描线的计算耗时，单位为微秒。
		std::vector<std::uint8_t>               ready(lines);            // 每条线的出分状态，0 为预热，1 为已评分。
		// 各视图借用上面的数组，覆盖本次回放的全部扫描线。
		const hyperad::benchmark::ReplayBuffers buffers{scan, scores, ready, elapsed_us};
		using hyperad::benchmark::replay;
		const std::string_view variant = argv[1]; // 驱动脚本指定的实现名称，用于在计时前选择一次检测器。
		if (variant == "eigen") replay<hyperad::Erx<>>(config, weights, buffers);
		else if (variant == "baseline_runtime") replay<hyperad::baseline::Erx<>>(config, weights, buffers);
		else if (variant == "baseline_fixed") hyperad::benchmark::replay_fixed(config, weights, buffers);
		else throw std::invalid_argument("Unknown ERX benchmark variant");

		std::ofstream output{argv[3], std::ios::binary}; // 结果文件，依次写出逐行状态、微秒耗时及逐像素分数。
		output.exceptions(std::ios::badbit | std::ios::failbit);
		output.write(reinterpret_cast<const char*>(ready.data()), ready.size());
		output.write(reinterpret_cast<const char*>(elapsed_us.data()), elapsed_us.size() * sizeof(double));
		output.write(reinterpret_cast<const char*>(scores.data()), scores.size() * sizeof(double));
		output.close();
		return 0;
	}
	catch (const std::exception& error)
	{
		// 将本次回放失败的原因传给命令行调用方。
		std::cerr << error.what() << '\n';
		return 1;
	}
}
