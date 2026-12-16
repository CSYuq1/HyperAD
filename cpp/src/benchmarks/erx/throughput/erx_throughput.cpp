// 回放 ERX 扫描数据，测量出分阶段的吞吐量并写出分数。

#include "hyperad/erx/erx_config.hpp"
#ifdef ERX_AOT_TYPE
#include "aot_d20.hpp"
#endif
#ifdef ERX_USE_EIGEN
#include "hyperad/erx/eigen_erx_detector.hpp"
#else
#include "hyperad/erx/erx_baseline.hpp"
#endif
#include <algorithm>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <string_view>
#include <limits>
#include <span>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace
{

#if defined(ERX_AOT_TYPE)
using Detector = hyperad::detail::FixedEigenErx<ERX_DIMENSION, hyperad::detail::ERX_AOT_TYPE>;
#elif defined(ERX_USE_EIGEN) && ERX_DIMENSION
using Detector = hyperad::detail::FixedEigenErx<ERX_DIMENSION>;
#elif defined(ERX_USE_EIGEN)
using Detector = hyperad::Erx<>;
#else
using Detector = hyperad::baseline::Erx<ERX_DIMENSION ? ERX_DIMENSION : std::dynamic_extent>;
#endif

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

	// 等待 perf 确认已切换计数器，使采样窗口与出分阶段对齐。
	void set_perf_sampling(std::ostream& commands, std::istream& acknowledgements, bool enable)
	{
		commands << (enable ? "enable\n" : "disable\n") << std::flush;
		std::string ack;
		// 部分 perf 版本在换行后还写入 NUL，下次读取时将其去除。
		std::getline(acknowledgements, ack);
		std::erase(ack, '\0');
		if (!acknowledgements || ack != "ack")
			throw std::runtime_error("Missing perf control acknowledgement");
	}
}

// 接收扫描输入和分数输出两个文件路径；标准输出仅返回整段出分行的耗时（纳秒）。
int erx_throughput(int argc, char** argv)
{
	try
	{
		constexpr auto usage =
			"Usage: target scan.bin scores.bin [--progress] [--repeat N] [--perf-control COMMAND_FIFO ACK_FIFO] [--trace-markers]";
		if (argc < 3) throw std::invalid_argument(usage);
		bool live = false;
		bool trace_markers = false;
		std::size_t repeats = 1;
		std::ofstream perf_commands;
		std::ifstream perf_ack;
		for (int i = 3; i < argc; ++i)
		{
			const std::string_view flag = argv[i];
			if (flag == "--progress") live = true;
			else if (flag == "--trace-markers") trace_markers = true;
			else if (flag == "--repeat" && i + 1 < argc)
			{
				const std::string_view value = argv[++i];
				const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), repeats);
				if (error != std::errc{} || end != value.data() + value.size() || repeats == 0)
					throw std::invalid_argument("--repeat requires a positive integer");
			}
			else if (flag == "--perf-control" && i + 2 < argc && !perf_commands.is_open())
			{
				if (!std::filesystem::is_fifo(argv[i + 1]) || !std::filesystem::is_fifo(argv[i + 2]))
					throw std::invalid_argument("--perf-control requires two FIFOs");
				perf_commands.exceptions(std::ios::badbit | std::ios::failbit);
				perf_commands.open(argv[++i]);
				perf_ack.open(argv[++i]);
				if (!perf_ack) throw std::runtime_error("Cannot open perf acknowledgement FIFO");
			}
			else throw std::invalid_argument(usage);
		}
		const bool sample = perf_commands.is_open();
		if (trace_markers && (live || sample)) throw std::invalid_argument("Trace separately from progress and perf");
		if (sample && live) throw std::invalid_argument("Profile without --progress");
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
		const auto warmup = std::max<std::size_t>(1, config.buffer_len) - 1;
		using Clock = std::chrono::steady_clock;
		const auto block = live ? std::size_t{256} : lines - warmup;
		Clock::duration elapsed{};
		for (std::size_t repeat = 0; repeat < repeats; ++repeat)
		{
			Detector detector{config, weights}; // 每次回放从同一输入和全新的背景状态开始。
			const auto process = [&](std::size_t index)
			{
				return detector.process_line(std::span{scan}.subspan(index * stride, stride),
				                             std::span{scores}.subspan(index * config.pixels, config.pixels));
			};
			for (std::size_t i = 0; i < warmup; ++i)
				if (process(i)) throw std::runtime_error("Early output");

			if (sample) set_perf_sampling(perf_commands, perf_ack, true);
			// 让 strace 识别每轮正式检测的边界，标记写入位于计时区间外。
			if (trace_markers) std::cerr << "ERX_SCORE_BEGIN\n";
			for (auto first = warmup; first < lines;)
			{
				const auto count = std::min(block, lines - first);
				const auto begin = Clock::now();
				for (auto i = first; i < first + count; ++i)
					if (!process(i)) throw std::runtime_error("Missing score");
				const auto duration = Clock::now() - begin;
				elapsed += duration;
				first += count;
				if (live)
				{
					const double rate = count / std::chrono::duration<double>{duration}.count();
					std::cerr << std::fixed << std::setprecision(1) << first << '/' << lines
						<< " lines | " << rate << " lines/s | " << rate * config.pixels
						<< " spectra/s\n";
				}
			}
			if (trace_markers) std::cerr << "ERX_SCORE_END\n";
			if (sample) set_perf_sampling(perf_commands, perf_ack, false);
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
