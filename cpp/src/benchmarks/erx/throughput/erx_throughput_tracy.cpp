// 回放带 Tracy 埋点的 ERX 实现，预热后开启记录。固定维 Eigen 另支持独立分位数统计。
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <span>
#include <stdexcept>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#ifdef ERX_MANUAL
#include "hyperad/erx/erx_baseline_tracy.hpp"
#ifdef ERX_RUNTIME
using Detector = hyperad::profile::baseline::Erx<>;
#else
using Detector = hyperad::profile::baseline::Erx<ERX_DIM>;
#endif
using Clock = std::chrono::steady_clock;
#else
#include "hyperad/erx/eigen_erx_detector_tracy.hpp"
using namespace hyperad::profile;
#ifdef ERX_RUNTIME
using Detector = hyperad::profile::Erx<>;
#else
using Detector = hyperad::profile::detail::FixedEigenErx<ERX_DIM>;
#endif
#endif
using hyperad::ErxConfig;
// Validate products before allocating or reading scan buffers.
size_t product(size_t a, size_t b)
{
	if (!a || !b || a > std::numeric_limits<std::streamsize>::max() / sizeof(double) / b)
		throw std::invalid_argument("Invalid shape");
	return a * b;
}

#ifndef TRACY_ENABLE
// Retain individual rows and pool nearest-rank percentiles across scored replays.
void report(const std::vector<Row>& rows, const std::vector<Column>& pixels, size_t per, size_t warm, bool normalized,
            const std::string&      prefix)
{
	std::ofstream raw, summary;
	raw.exceptions(std::ios::failbit | std::ios::badbit);
	summary.exceptions(std::ios::failbit | std::ios::badbit);
	raw.open(prefix + ".rows.csv");
	summary.open(prefix + ".summary.csv");
	const auto normalize = std::to_underlying(RowPhase::normalize);
	raw << "replay,line";
	for (size_t j = 0; j < names.size(); ++j)
		if (j != normalize || normalized) raw << ',' << names[j] << "_ns";
	raw << '\n';
	for (size_t i = 0; i < rows.size(); ++i)
	{
		raw << i / per + 1 << ',' << warm + i % per + 1;
		for (size_t j = 0; j < names.size(); ++j)
			if (j != normalize || normalized) raw << ',' << rows[i][j];
		raw << '\n';
	}
	summary << "parent,zone,count,p50_us,p95_us,p99_us,max_us\n" << std::fixed << std::setprecision(3);
	// Each row-level node is called once per line. The innermost two run once per pixel.
	auto emit = [&](const char* parent, const char* name, const auto& samples, size_t j)
	{
		std::vector<long long> v;
		v.reserve(samples.size());
		for (const auto& sample : samples)
		{
			if (sample[j] < 0) throw std::logic_error("Missing Eigen hook");
			v.push_back(sample[j]);
		}
		std::sort(v.begin(), v.end());
		summary << parent << ',' << name << ',' << v.size();
		for (size_t p : {50, 95, 99, 100}) summary << ',' << v[(v.size() * p - 1) / 100] / 1000.;
		summary << '\n';
	};
	const auto process_line = std::to_underlying(RowPhase::process_line);
	const auto projection = std::to_underlying(RowPhase::projection);
	const auto scale_and_add_to = std::to_underlying(RowPhase::scale_and_add_to);
	const auto sparse_dense_run = std::to_underlying(RowPhase::sparse_dense_run);
	const auto run_col = std::to_underlying(ColumnPhase::run_col);
	const auto run_col_impl = std::to_underlying(ColumnPhase::run_col_impl);
	emit("replay", names[process_line], rows, process_line);
	emit(names[process_line], names[projection], rows, projection);
	emit(names[projection], names[scale_and_add_to], rows, scale_and_add_to);
	for (auto j = scale_and_add_to + 1; j <= sparse_dense_run; ++j)
		emit(names[j - 1], names[j], rows, j);
	emit(names[sparse_dense_run], column_names[run_col], pixels, run_col);
	emit(column_names[run_col], column_names[run_col_impl], pixels, run_col_impl);
	for (auto j = std::to_underlying(RowPhase::line_mean); j <= normalize; ++j)
		if (j != normalize || normalized) emit(names[process_line], names[j], rows, j);
	raw.close();
	summary.close();
}
#endif

// Load the scan once, reset the background per replay, and exclude all warmup lines.
int main(int argc, char** argv) try
{
	if (argc < 3 || argc > 4) throw std::invalid_argument("Usage: executable scan.bin output_prefix [replays]");
	const std::string arg = argc == 4 ? argv[3] : "10";
	if (arg.empty() || arg.find_first_not_of("0123456789") != std::string::npos) throw
		std::invalid_argument("Invalid repeats");
	const size_t  repeats = std::stoull(arg);
	ErxConfig     c;
	size_t        lines = 0, d = 0;
	std::ifstream in(argv[1], std::ios::binary);
	in.exceptions(std::ios::badbit | std::ios::failbit);
	in >> lines >> c.pixels >> c.bands >> d >> c.buffer_len >> c.momentum >> c.normalise_md;
	if (in.get() != '\n' || d != ERX_DIM || c.pixels < 2 || !repeats || lines < c.buffer_len || !(
		    c.momentum >= 0 && c.momentum <= 1))
		throw std::invalid_argument("Check scan dimensions and ERX_DIM");
	if (d) c.projection_dims = d; else c.projection_dims.reset();
	const size_t        stride = product(c.pixels, c.bands), warm = std::max<size_t>(1, c.buffer_len) - 1;
	std::vector<double> weights(d ? product(d, c.bands) : 0), scan(product(lines, stride)), scores(product(lines, c.pixels),
		                    -12345.);
	if (d) in.read(reinterpret_cast<char*>(weights.data()), weights.size() * sizeof(double));
	in.read(reinterpret_cast<char*>(scan.data()), scan.size() * sizeof(double));
#ifdef TRACY_ENABLE
#ifndef ERX_MANUAL
	Row scratch{};
#endif
	// 仅在无 GUI 的结果校验中跳过连接等待，仍执行同一套埋点。
	const bool wait = std::getenv("HYPERAD_TRACY_NO_WAIT") == nullptr;
	if (wait)
	std::cerr << "Connect Tracy 0.15.0 to 127.0.0.1 within 60 seconds.\n";
	auto deadline = Clock::now() + std::chrono::seconds(60);
	while (wait && !TracyIsConnected)
	{
		if (Clock::now() > deadline) throw std::runtime_error("Tracy connection timed out");
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
	}
#else
	std::vector<Row> rows(product(lines - warm, repeats));
	for (auto& row : rows) row.fill(-1);
	std::vector<Column> pixels(product(rows.size(), c.pixels), Column{-1, -1});
#endif
	for (size_t r = 0; r < repeats; ++r)
	{
		Detector detector(c, weights);
		for (size_t i = 0; i < lines; ++i)
		{
			if (i >= warm)
			{
#ifdef TRACY_ENABLE
#ifdef ERX_MANUAL
				hyperad::profile::baseline::recording = true;
#else
				current = &scratch;
#endif
#else
				current = &rows[r * (lines - warm) + i - warm];
				columns = pixels.data() + (r * (lines - warm) + i - warm) * c.pixels;
#endif
			}
			if (detector.process_line(std::span{scan}.subspan(i * stride, stride),
			                          std::span{scores}.subspan(i * c.pixels, c.pixels)) != (i >= warm))
				throw std::logic_error("Unexpected scoring window");
		}
#ifdef ERX_MANUAL
		hyperad::profile::baseline::recording = false;
#else
		current = nullptr;
#endif
#ifdef TRACY_ENABLE
		// 标记一次完整回放的结束，便于在 Tracy 时间线上区分轮次。
		FrameMark;
#endif
	}
#ifndef TRACY_ENABLE
	report(rows, pixels, lines - warm, warm, c.normalise_md, argv[2]);
#endif
	std::ofstream out;
	out.exceptions(std::ios::failbit | std::ios::badbit);
	out.open(std::string(argv[2]) + ".scores.bin", std::ios::binary);
	out.write(reinterpret_cast<const char*>(scores.data()), scores.size() * sizeof(double));
	out.close();
	return 0;
}
catch (const std::exception& e)
{
	std::cerr << e.what() << '\n';
	return 1;
}
