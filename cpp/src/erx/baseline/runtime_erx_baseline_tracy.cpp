// Tracy 版动态手写 ERX，记录各阶段和逐像素投影。
// 实现运行时维数的手写 ERX，对逐行光谱执行投影、背景更新和异常评分。

#include "hyperad/erx/erx_baseline_tracy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace hyperad::profile::baseline
{
	namespace
	{
		constexpr double ridge = 1e-5;  // 每次对角正则化增加的方差，行统计和最终分解分别加一次。

		// 检查运行时尺寸的乘积，避免溢出后分配过小的缓冲区。
		std::size_t product(std::size_t a, std::size_t b)
		{
			// a、b 是待分配矩阵的两个维数，乘积以元素计。
			if (a && b > std::numeric_limits<std::size_t>::max() / a)
				throw std::length_error("ERX shape overflow");
			return a * b;
		}

		// 用本行的总体标准差原地标准化；完全相同的零距离会得到 NaN。
		void normalise(std::span<double> scores)
		{
			// 测本行分数的均值、总体标准差以及原地标准化。
			ZoneNamed(zone, recording);
			const double mean = std::accumulate(scores.begin(), scores.end(), 0.0) / scores.size();  // 标准化前本行所有像素距离的算术平均值。
			double sum = 0;  // 所有像素距离对本行均值的离差平方和。
			// value 引用一个像素的距离；先中心化，统计平方和后再统一缩放。
			for (double& value : scores)
			{
				value -= mean;
				sum   += value * value;
			}
			const double sigma = std::sqrt(sum / scores.size());  // 本行所有距离的总体标准差，除数为像素数。
			for (double& value : scores) value /= sigma;
		}
	} // namespace

	// 一次分配工作区，并将固定矩阵或随机生成的非零权重按投影分量压缩存储。
	Erx<>::Erx(ErxConfig config, std::span<const double> weights)
		: config_(config), dims_(config.projection_dims.value_or(config.bands)),
		  input_size_(product(config.pixels, config.bands))
	{
		if (!dims_ || !config.bands || config.pixels < 2 ||
		    !(0 <= config.momentum && config.momentum <= 1))
			throw std::invalid_argument("Invalid ERX configuration");
		if (!weights.empty() && (!config.projection_dims || weights.size() != product(dims_, config.bands)))
			throw std::invalid_argument("Invalid ERX projection shape");

		mean_.resize(dims_);
		line_mean_.resize(dims_);
		scratch_.resize(dims_);
		covariance_.resize(product(dims_, dims_));
		factor_.resize(covariance_.size());
		if (!config.projection_dims) return;

		projected_.resize(product(config.pixels, dims_));
		std::mt19937_64             generator{config.seed};  // 按配置种子初始化，依次生成各位置的非零选择和符号。
		const double density = 1 / std::sqrt(config.bands);  // 随机投影中每个权重非零的概率，为原始波段数平方根的倒数。
		const double scale = 1 / std::sqrt(density * dims_);  // 非零随机权重的绝对值，用于补偿稀疏采样和投影维数。
		std::bernoulli_distribution present{density};  // 抽样决定当前矩阵位置是否非零。
		std::bernoulli_distribution positive{0.5};  // 为已选中的非零权重等概率分配正负号。
		offsets_.push_back(0);
		// i 选择投影分量，b 遍历该分量可能使用的原始波段。
		for (std::size_t i = 0; i < dims_; ++i)
		{
			for (std::size_t b = 0; b < config.bands; ++b)
			{
				double weight = 0;  // 当前输出分量与输入波段之间的投影系数；零项不存储。
				if (!weights.empty()) weight = weights[i * config.bands + b];
				else if (present(generator)) weight = positive(generator) ? scale : -scale;
				if (!std::isfinite(weight)) throw std::invalid_argument("Nonfinite ERX projection");
				if (weight == 0) continue;
				columns_.push_back(b);
				weights_.push_back(weight);
			}
			offsets_.push_back(weights_.size());
		}
	}

	// 按像素读取连续波段，只对每个投影分量的非零权重做乘加。
	std::span<const double> Erx<>::project(std::span<const double> input)
	{
		// 测整行投影，包含所有 project_pixel 子区间。全波段直通时只执行判断和返回。
		ZoneNamed(zone, recording);
		if (!config_.projection_dims) return input;
		for (std::size_t p = 0; p < config_.pixels; ++p)
		{
			// p 是行内像素号；i 是输出分量号，k 是该分量非零权重的存储下标。
			// 每个像素记录一次，覆盖读取其光谱、计算所有投影分量的稀疏点积以及写回。
			ZoneNamedN(pixelZone, "project_pixel", recording);
			auto spectrum = input.subspan(p * config_.bands, config_.bands);  // 借用当前像素连续的输入波段，生命周期限于本次评分或投影。
			for (std::size_t i = 0; i < dims_; ++i)
			{
				double value = 0;  // 当前像素与投影矩阵第 i 行的点积累加器。
				for (auto k = offsets_[i]; k < offsets_[i + 1]; ++k)
					value += spectrum[columns_[k]] * weights_[k];
				projected_[p * dims_ + i] = value;
			}
		}
		return projected_;
	}

	// 用行均值中心化后累加下三角，以 pixels-1 归一化，加入正则项再做 EMA。
	void Erx<>::update_background(std::span<const double> line)
	{
		// 测本行各分量的均值、下三角样本协方差及正则化，再初始化或更新背景。
		ZoneNamed(zone, recording);
		// line 按像素优先排列；p 是像素号，i、j 是有效分量，协方差只需 j ≤ i 的部分。
		std::fill(line_mean_.begin(), line_mean_.end(), 0);
		for (std::size_t p = 0; p < config_.pixels; ++p)
			for (std::size_t i = 0; i < dims_; ++i)
				line_mean_[i] += line[p * dims_ + i];
		// value 此时是一个分量在所有像素上的总和，原地除以行宽得到均值。
		for (auto& value : line_mean_) value /= config_.pixels;

		// 分解前复用 factor_ 保存当前行的协方差累加值。
		std::fill(factor_.begin(), factor_.end(), 0);
		for (std::size_t p = 0; p < config_.pixels; ++p)
		{
			for (std::size_t i = 0; i < dims_; ++i)
				scratch_[i] = line[p * dims_ + i] - line_mean_[i];
			for (std::size_t i = 0; i < dims_; ++i)
				for (std::size_t j = 0; j <= i; ++j)
					factor_[i * dims_ + j] += scratch_[i] * scratch_[j];
		}
		for (std::size_t i = 0; i < dims_; ++i)
		{
			if (seen_ == 0) mean_[i] = line_mean_[i];
			else mean_[i]            -= (mean_[i] - line_mean_[i]) * config_.momentum;
			for (std::size_t j = 0; j <= i; ++j)
			{
				const auto k = i * dims_ + j;  // 矩阵下三角元素 (i,j) 的行优先偏移。
				double value = factor_[k] / (config_.pixels - 1);  // 当前行第 (i,j) 项的样本协方差，对角项随后加正则。
				if (i == j) value += ridge;
				if (seen_ == 0) covariance_[k] = value;
				else covariance_[k]            -= (covariance_[k] - value) * config_.momentum;
			}
		}
	}

	// i、j 指向因子的行和列，k 遍历两行中已经求出的公共前缀 [0,j)。
	void Erx<>::factorise()
	{
		// 测对背景协方差加对角正则项，以及下三角 Cholesky 因子的计算。
		ZoneNamed(zone, recording);
		for (std::size_t i = 0; i < dims_; ++i)
		{
			for (std::size_t j = 0; j <= i; ++j)
			{
				double value = covariance_[i * dims_ + j];  // 从该协方差元素减去已知分量的乘积后得到分解余项。
				if (i == j) value += ridge;
				for (std::size_t k = 0; k < j; ++k)
					value -= factor_[i * dims_ + k] * factor_[j * dims_ + k];
				if (i == j && !(value > 0))
					throw std::domain_error("ERX covariance is not positive definite");
				factor_[i * dims_ + j] = i == j ? std::sqrt(value) : value / factor_[j * dims_ + j];
			}
		}
	}

	// 对像素 p 前代：i 是正在求解的分量，j 遍历已求出的分量；output[p] 接收完整距离。
	void Erx<>::score(std::span<const double> line, std::span<double> output)
	{
		// 测整行像素的中心化、前代、平方和与开方，直到写完马氏距离。
		ZoneNamed(zone, recording);
		for (std::size_t p = 0; p < config_.pixels; ++p)
		{
			double sum = 0;  // 当前像素所有已解白化分量的平方和。
			for (std::size_t i = 0; i < dims_; ++i)
			{
				double value = line[p * dims_ + i] - mean_[i];  // 中心化后再逐项扣除已解分量的贡献。
				for (std::size_t j = 0; j < i; ++j) value -= factor_[i * dims_ + j] * scratch_[j];
				scratch_[i] = value / factor_[i * dims_ + i];
				sum         += scratch_[i] * scratch_[i];
			}
			output[p] = std::sqrt(sum);
		}
	}

	// 先检查两个缓冲区的长度，再消费本行；计数在完成预热后饱和。
	bool Erx<>::process_line(std::span<const double> input, std::span<double> output)
	{
		// 测整行检测，包含尺寸检查、投影、背景更新、预热判断、分解、评分和可选标准化。
		ZoneNamed(zone, recording);
		if (input.size() != input_size_ || output.size() != config_.pixels)
			throw std::invalid_argument("Invalid ERX line or output shape");
		auto line = project(input);  // 直通时借用 input，投影时借用对象的 projected_。
		update_background(line);
		if (seen_ == 0 || seen_ < config_.buffer_len) ++seen_;
		if (seen_ < config_.buffer_len) return false;
		factorise();
		score(line, output);
		if (config_.normalise_md) normalise(output);
		return true;
	}
} // namespace hyperad::profile::baseline
