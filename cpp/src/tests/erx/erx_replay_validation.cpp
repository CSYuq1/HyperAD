// 用确定的扫描数据比较 Eigen 和手写 ERX，检查预热边界与逐像素分数。

#include "hyperad/erx/erx_baseline.hpp"
#include "hyperad/erx/eigen_erx_detector.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>

namespace
{
	constexpr std::size_t lines      = 12;
	constexpr std::size_t pixels     = 16;
	constexpr std::size_t bands      = 5;
	constexpr std::size_t buffer_len = 4;
	constexpr double      sentinel   = -12345.0;

	struct ReplayResult
	{
		std::array<double, lines * pixels> scores;
		std::array<bool, lines> ready{};
	};

	template <class Detector>
	ReplayResult replay(hyperad::ErxConfig config, std::span<const double> projection,
	                    std::span<const double> scan)
	{
		Detector detector{config, projection};
		ReplayResult result;
		result.scores.fill(sentinel);
		for (std::size_t line = 0; line < lines; ++line)
		{
			const auto input = scan.subspan(line * pixels * bands, pixels * bands);
			auto output = std::span{result.scores}.subspan(line * pixels, pixels);
			result.ready[line] = detector.process_line(input, output);
		}
		return result;
	}

	void validate(const ReplayResult& actual, const ReplayResult& reference)
	{
		for (std::size_t line = 0; line < lines; ++line)
		{
			const bool ready = line + 1 >= buffer_len;
			if (actual.ready[line] != ready || reference.ready[line] != ready)
				throw std::runtime_error("Unexpected ERX scoring boundary");
			for (std::size_t pixel = 0; pixel < pixels; ++pixel)
			{
				const auto index    = line * pixels + pixel;
				const auto score    = actual.scores[index];
				const auto expected = reference.scores[index];
				if (!ready)
				{
					if (score != sentinel || expected != sentinel)
						throw std::runtime_error("ERX wrote a score during warmup");
				}
				else if (!std::isfinite(score) || !std::isfinite(expected) ||
				         std::abs(score - expected) > 1e-9 + 1e-9 * std::abs(expected))
				{
					throw std::runtime_error("ERX score differs from the C++ baseline");
				}
			}
		}
	}
} // namespace

int erx_replay_validation(int, char**)
{
	try
	{
		std::array<double, lines * pixels * bands> scan;
		std::mt19937                               generator{23};
		for (auto& value : scan)
			value = static_cast<double>(generator()) / std::mt19937::max();

		// 共享确定的投影权重，覆盖全波段和原对照实验使用的投影维数。
		std::array<double, bands * bands> weights{};
		for (std::size_t band = 0; band < bands; ++band)
			weights[band * bands + band] = 1.0;

		const auto validate_dimension = [&]<std::size_t Dimension>()
		{
			hyperad::ErxConfig config{};
			config.pixels          = pixels;
			config.bands           = bands;
			config.buffer_len      = buffer_len;
			config.momentum        = 0.1;
			config.projection_dims = Dimension ? std::optional{Dimension} : std::nullopt;
			const auto projection  = std::span{weights}.first(Dimension * bands);
			using FixedBaseline = hyperad::baseline::Erx<Dimension ? Dimension : bands>;
			for (const bool normalise : {false, true})
			{
				config.normalise_md = normalise;
				const auto eigen = replay<hyperad::Erx<>>(config, projection, scan);
				const auto runtime = replay<hyperad::baseline::Erx<>>(config, projection, scan);
				const auto fixed = replay<FixedBaseline>(config, projection, scan);
				validate(eigen, runtime);
				validate(fixed, runtime);
			}
		};
		validate_dimension.operator()<0>();
		validate_dimension.operator()<1>();
		validate_dimension.operator()<3>();
		validate_dimension.operator()<5>();
		return 0;
	}
	catch (const std::exception& error)
	{
		std::cerr << error.what() << '\n';
		return 1;
	}
}
