#include "hyperad/erx/erx_config.hpp"
#ifdef ERX_USE_EIGEN
#if ERX_DIMENSION
#include "hyperad/benchmarks/erx/throughput/fixed_eigen_erx.hpp"
using Detector = hyperad::benchmark::FixedEigenErx<ERX_DIMENSION>;
#else
#include "hyperad/erx/eigen_erx_detector.hpp"
using Detector = hyperad::Erx<>;
#endif
#else
#include "hyperad/benchmarks/erx/fixed_erx_baseline.hpp"
using Detector = hyperad::baseline::Erx<ERX_DIMENSION ? ERX_DIMENSION : std::dynamic_extent>;
#endif
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <filesystem>
#include <iomanip>
#include <string>
#include <string_view>
#include <unistd.h>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace
{
	// 检查二维 double 缓冲区的字节长度，返回元素数。
	std::size_t elements(std::size_t rows, std::size_t cols)
	{
		constexpr auto limit = std::numeric_limits<std::streamsize>::max() / sizeof(double); // 单次流读取可表示的元素数。
		if (cols && rows > limit / cols) throw std::length_error("Scan shape overflow");
		return rows * cols;
	}

	// 按文件中的双精度布局一次读入整段输入，读取失败由流抛出异常。
	std::vector<double> read_values(std::ifstream& file, std::size_t count)
	{
		std::vector<double> values(count); // 容纳整个输入矩阵。
		if (count) file.read(reinterpret_cast<char*>(values.data()), count * sizeof(double));
		return values;
	}
}

// CLion 点击运行时用项目 Python 读取数据集；exec 后保留同一个控制台和退出状态。
static int launch_live(const char* dataset)
{
	const auto binary    = std::filesystem::read_symlink("/proc/self/exe"); // 当前选中的目标。
	const auto dimension = std::to_string(ERX_DIMENSION);                   // 与该二进制绑定的投影维数。
	execl(ERX_TEST_PYTHON, ERX_TEST_PYTHON, "-u", ERX_RUNNER, "--live", binary.c_str(),
	      dimension.c_str(), "--datasets", dataset, static_cast<char*>(nullptr));
	throw std::runtime_error("Cannot start project Python: " ERX_TEST_PYTHON);
}

// 接收扫描输入和分数输出两个文件路径；标准输出仅返回整段出分行的耗时（纳秒）。
int erx_throughput(int argc, char** argv)
{
	try
	{
		if (argc == 1) return launch_live("Beach");
		if (argc == 3 && std::string_view{argv[1]} == "--dataset") return launch_live(argv[2]);
		const bool live = argc == 4 && std::string_view{argv[3]} == "--progress"; // 仅交互回放输出分段速率。
		if (argc != 3 && !live)
			throw std::invalid_argument("Usage: target [--dataset Beach|Synthetic|SNP]");
		std::ifstream file{argv[1], std::ios::binary}; // 文本头之后是权重与逐行光谱。
		file.exceptions(std::ios::badbit | std::ios::failbit);
		hyperad::ErxConfig config{};  // 共享实验参数。
		std::size_t        lines = 0; // 输入行数。
		std::size_t        dims  = 0; // 投影维数，0 为直通。
		file >> lines >> config.pixels >> config.bands >> dims >> config.buffer_len
			>> config.momentum >> config.normalise_md;
		if (file.get() != '\n' || dims != ERX_DIMENSION || config.pixels < 2 || !config.bands ||
		    !lines || lines < config.buffer_len || !(config.momentum >= 0 && config.momentum <= 1))
			throw std::invalid_argument("Invalid throughput input header");
		config.projection_dims       = dims ? std::optional{dims} : std::nullopt;
		const auto          stride   = elements(config.pixels, config.bands);           // 每行输入元素数。
		const auto          weights  = read_values(file, elements(dims, config.bands)); // 固定投影矩阵；直通时为空。
		const auto          scan     = read_values(file, elements(lines, stride));      // 计时前完整读入。
		constexpr double    sentinel = -12345;                                          // Python 检查预热行的输出。
		std::vector<double> scores(elements(lines, config.pixels), sentinel);           // 每行有独立的可写输出。
		Detector            detector{config, weights};                                  // 整次回放持有同一背景。
		// 用相同的切片规则消费第 index 条预热线或计时线。
		const auto          process = [&](std::size_t index)
		{
			return detector.process_line(std::span{scan}.subspan(index * stride, stride),
			                             std::span{scores}.subspan(index * config.pixels, config.pixels));
		};
		const auto warmup = std::max<std::size_t>(1, config.buffer_len) - 1; // 首次出分前的行数。
		for (std::size_t i = 0; i < warmup; ++i)
			if (process(i)) throw std::runtime_error("Early output");
		using Clock           = std::chrono::steady_clock;
		// 成批计时，每段只读两次时钟；批量实验以整个出分区间为一段。
		const auto      block = live ? std::size_t{256} : lines - warmup; // 交互刷新间隔，以出分行计。
		Clock::duration elapsed{};                                        // 所有已完成分段的计算时间，不含控制台输出。
		for (auto first = warmup; first < lines;)
		{
			const auto count = std::min(block, lines - first); // 末段可能不足 256 行。
			const auto begin = Clock::now();
			for (auto i = first; i < first + count; ++i)
				if (!process(i)) throw std::runtime_error("Missing score");
			const auto duration = Clock::now() - begin; // 本段的服务时间。
			elapsed             += duration;
			first               += count;
			if (live)
			{
				const double rate = count / std::chrono::duration<double>{duration}.count();
				std::cerr << std::fixed << std::setprecision(1) << first << '/' << lines
					<< " lines | " << rate << " lines/s | " << rate * config.pixels
					<< " spectra/s\n";
			}
		}
		std::ofstream result{argv[2], std::ios::binary}; // 验证结果在计时区间之外写盘。
		result.exceptions(std::ios::failbit | std::ios::badbit);
		result.write(reinterpret_cast<const char*>(scores.data()), scores.size() * sizeof(double));
		result.close();
		std::cout << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count() << '\n';
		return 0;
	}
	catch (const std::exception& error)
	{
		std::cerr << error.what() << '\n';
		return 1;
	}
}
