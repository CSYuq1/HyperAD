// Tracy 版 RX 评分器，复用公开接口，单独链接进分析程序。
#include <tracy/Tracy.hpp>
// 实现 RX 的标量完整评分、阈值提前退出和分块评分路径。

#include "hyperad/rx/rx_threshold_scorer.hpp"

#include <limits>
#include <stdexcept>

namespace hyperad::rx
{
	namespace
	{
		// 求单像素的距离判定并返回实际处理的分量数。
		// early_exit_interval 指每隔多少个白化分量检查是否提前退出，0 表示关闭检查。
		template <std::size_t early_exit_interval>
		Decision score_pixel(Spectrum         spectrum, CholeskyFactor factor, float threshold,
		                     std::span<float> whitened)
		{
			// spectrum 是中心化像素，factor 是 L，threshold 为距离平方阈值；i 是当前分量，j 是已解分量。
			const auto bands            = spectrum.size(); // 每个光谱含有的波段数，也是前代求解的维数。
			float      squared_distance = 0.0F;            // 已求分量的平方和，用于与距离平方阈值比较。
			// 前代求解 L * y = x。whitened 存放已经求出的 y 分量。
			for (std::size_t i = 0; i < bands; ++i)
			{
				const auto* row      = factor.data() + i * bands; // 下三角因子当前行的起始地址，只访问对角及其左侧元素。
				float       residual = spectrum[i];               // 扣除先前分量贡献后的剩余量，除以对角元得到当前白化分量。
				for (std::size_t j = 0; j < i; ++j)
				{
					residual -= row[j] * whitened[j];
				}
				whitened[i]      = residual / row[i];
				squared_distance += whitened[i] * whitened[i];
				if constexpr (early_exit_interval > 0)
				{
					// 剩余项是非负平方，部分和一旦超过阈值，最终判定也一定为异常。
					if ((i + 1) % early_exit_interval == 0 && squared_distance > threshold)
					{
						return {true, i + 1};
					}
				}
			}
			return {squared_distance > threshold, bands};
		}

		// 将已校验的扫描线切成逐像素光谱，复用同一块白化缓冲区并按像素顺序写入判定。
		template <std::size_t early_exit_interval>
		void score_line(Line             line, CholeskyFactor factor, float threshold, Decisions out,
		                std::span<float> whitened)
		{
			const auto bands = whitened.size(); // 每个光谱含有的波段数，也是前代求解的维数。
			// pixel 同时索引输入光谱与 out 中对应的判定。
			for (std::size_t pixel = 0; pixel < out.size(); ++pixel)
			{
				const auto spectrum = line.subspan(pixel * bands, bands); // 借用当前像素连续的输入波段，生命周期限于本次评分或投影。
				out[pixel]          = score_pixel<early_exit_interval>(spectrum, factor, threshold, whitened).alarm;
			}
		}
	}

	// 先保证后续的 bands² 尺寸计算安全，再为两条评分路径分配工作区。
	Scorer::Scorer(std::size_t bands) : bands_(bands)
	{
		if (bands == 0 || bands > std::numeric_limits<std::size_t>::max() / bands)
		{
			throw std::invalid_argument("Invalid band count");
		}
		// 只在创建评分器时分配，后续逐行和逐像素复用。
		scalar_scratch_.resize(bands);
		simd_scratch_.resize(bands);
	}

	// 这里只核对因子的存储长度。调用方负责提供数值有效的 Cholesky 因子。
	void Scorer::check_factor(CholeskyFactor factor) const
	{
		// 只测背景因子的尺寸校验，因子由调用方准备。
		ZoneScoped;
		if (factor.size() != bands_ * bands_)
		{
			throw std::invalid_argument("Expected a square Cholesky factor matching the band count");
		}
	}

	// 输入必须包含整数个光谱，且每个光谱都有一个对应的输出槽位。
	void Scorer::check_line(Line line, CholeskyFactor factor, Decisions out) const
	{
		// 测整行输入和输出槽位的尺寸校验，包含 check_factor 子区间。
		ZoneScoped;
		check_factor(factor);
		if (line.size() % bands_ != 0 || line.size() / bands_ != out.size())
		{
			throw std::invalid_argument("Expected one decision slot per pixel in the scan line");
		}
	}

	// 先校验单像素输入长度，再将判定和白化分量计数一并返回给基准校验。
	Decision Scorer::score_pixel_checkpoint8(Spectrum spectrum, CholeskyFactor factor, float threshold)
	{
		// 测单像素校验和前代，每解完 8 个分量检查是否可以提前判定。
		ZoneScoped;
		check_factor(factor);
		if (spectrum.size() != bands_)
		{
			throw std::invalid_argument("Spectrum does not match the band count");
		}
		return score_pixel<8>(spectrum, factor, threshold, scalar_scratch_);
	}

	// 向完整标量内核传入已校验的整行数据，作为其他路径的判定参照。
	void Scorer::score_line_scalar(Line line, CholeskyFactor factor, float threshold, Decisions out)
	{
		// 测整行校验及完整标量评分，每个像素都求解所有分量。
		ZoneScoped;
		check_line(line, factor, out);
		score_line<0>(line, factor, threshold, out, scalar_scratch_);
	}

	// 整行只做一次尺寸校验，之后对每个像素走每 8 个分量检查一次的路径。
	void Scorer::score_line_checkpoint8(Line line, CholeskyFactor factor, float threshold, Decisions out)
	{
		// 测整行校验及逐像素的提前退出评分，每 8 个分量检查一次阈值。
		ZoneScoped;
		check_line(line, factor, out);
		score_line<8>(line, factor, threshold, out, scalar_scratch_);
	}

	// 对完整像素块并行展开前代求解，最后补齐余下像素的判定。
	void Scorer::score_line_simd(Line line, CholeskyFactor factor, float threshold, Decisions out)
	{
		// 测整行校验、完整像素块的评分以及尾部标量评分，包含判定写回。
		ZoneScoped;
		check_line(line, factor, out);
		const auto block_end = out.size() - out.size() % lanes; // 最后一个完整像素块之后的首个下标，同时是标量尾段起点。
		// 把同一波段在多个像素上的中间值放在连续的 lane 上，便于编译器向量化。
		// block 是块首像素号，lane 是块内偏移；i、j 分别是当前和已解的波段号。
		for (std::size_t block = 0; block < block_end; block += lanes)
		{
			std::array<float, lanes> squared_distance{}; // 块内每个像素各自的白化分量平方和。
			for (std::size_t i = 0; i < bands_; ++i)
			{
				const auto* row      = factor.data() + i * bands_; // 下三角因子当前行的起始地址，只访问对角及其左侧元素。
				auto&       residual = simd_scratch_[i];           // 扣除先前分量贡献后的剩余量，除以对角元得到当前白化分量。
				for (std::size_t lane = 0; lane < lanes; ++lane)
				{
					residual[lane] = line[(block + lane) * bands_ + i];
				}
				for (std::size_t j = 0; j < i; ++j)
				{
					for (std::size_t lane = 0; lane < lanes; ++lane)
					{
						residual[lane] -= row[j] * simd_scratch_[j][lane];
					}
				}
				for (std::size_t lane = 0; lane < lanes; ++lane)
				{
					residual[lane]         /= row[i];
					squared_distance[lane] += residual[lane] * residual[lane];
				}
			}
			for (std::size_t lane = 0; lane < lanes; ++lane)
			{
				out[block + lane] = squared_distance[lane] > threshold;
			}
		}
		// 最后不足一块的像素走标量路径，保持任意行宽下相同的判定规则。
		score_line<0>(line.subspan(block_end * bands_), factor, threshold,
		              out.subspan(block_end), scalar_scratch_);
	}
}
