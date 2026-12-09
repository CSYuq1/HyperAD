// Tracy 版动态 Eigen ERX，记录背景更新、求解及投影调用。
// 实现基于 Eigen 的 ERX 光谱投影、逐行背景更新和马氏距离评分。

#include "hyperad/erx/eigen_erx_detector_tracy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace hyperad::profile
{
	namespace
	{
		constexpr double ridge = 1e-5; // 每次对角正则化增加的方差，行统计和最终分解分别加一次。

		// 检查矩阵元素数和字节数，保证后续 Eigen::Index 尺寸转换和缓冲区长度有效。
		void check_shape(std::size_t rows, std::size_t cols)
		{
			// rows、cols 为待分配矩阵的行数、列数。
			constexpr auto limit = std::numeric_limits<Eigen::Index>::max() / sizeof(double);
			// 可用 Eigen::Index 表示字节数时，一次矩阵分配允许的最大 double 元素数。
			if (rows == 0 || cols == 0 || rows > limit / cols)
				throw std::invalid_argument("Invalid ERX matrix shape");
		}
	}

	// 准备均值、协方差、分解与整行工作区，并仅在启用投影时构造压缩稀疏矩阵。
	Erx<>::Erx(ErxConfig config, std::span<const double> weights) : config_(config)
	{
		const auto dims = config.projection_dims.value_or(config.bands); // 用于计算均值和协方差的有效维数。
		check_shape(config.pixels, config.bands);
		check_shape(dims, dims);
		check_shape(dims, config.pixels);
		if (config.pixels < 2 || !(0 <= config.momentum && config.momentum <= 1))
			throw std::invalid_argument("Invalid ERX configuration");
		if (config.projection_dims) check_shape(dims, config.bands);
		if (!weights.empty() && (!config.projection_dims || weights.size() != dims * config.bands))
			throw std::invalid_argument("Invalid ERX projection shape");

		centered_.resize(dims, config.pixels);
		mean_.resize(dims);
		line_mean_.resize(dims);
		covariance_.resize(dims, dims);
		line_cov_.setZero(dims, dims);
		cholesky_ = Eigen::LLT<Eigen::MatrixXd>{static_cast<Eigen::Index>(dims)};
		if (!config.projection_dims) return;

		projected_.resize(dims, config.pixels);
		projection_.resize(dims, config.bands);
		std::vector<Eigen::Triplet<double, Eigen::Index>> entries; // 非零投影权重的三元组（输出分量、输入波段、系数），仅构造时使用。
		std::mt19937_64 generator{config.seed}; // 按配置种子初始化，依次生成各位置的非零选择和符号。
		const double density = 1 / std::sqrt(config.bands); // 随机投影中每个权重非零的概率，为原始波段数平方根的倒数。
		const double scale = 1 / std::sqrt(density * dims); // 非零随机权重的绝对值，用于补偿稀疏采样和投影维数。
		std::bernoulli_distribution present{density}; // 抽样决定当前矩阵位置是否非零。
		std::bernoulli_distribution positive{0.5}; // 为已选中的非零权重等概率分配正负号。
		// i 是投影矩阵的行（输出分量），j 是列（原始波段）。
		for (std::size_t i = 0; i < dims; ++i)
		{
			for (std::size_t j = 0; j < config.bands; ++j)
			{
				double weight = 0; // 当前输出分量与输入波段之间的投影系数；零项不存储。
				if (!weights.empty()) weight = weights[i * config.bands + j];
				else if (present(generator)) weight = positive(generator) ? scale : -scale;
				if (!std::isfinite(weight)) throw std::invalid_argument("Nonfinite ERX projection");
				if (weight != 0) entries.emplace_back(i, j, weight);
			}
		}
		projection_.setFromTriplets(entries.begin(), entries.end());
	}

	// 行内中心化后用对称秩更新计算样本协方差，只使用下三角；首行直接初始化背景。
	void Erx<>::update_background(Line line)
	{
		// 测本行均值、中心化、样本协方差和正则化，再初始化或更新背景统计。
		ZoneNamed(zone, current != nullptr);
		line_mean_ = line.rowwise().mean();
		centered_  = line.colwise() - line_mean_;
		line_cov_.setZero();
		line_cov_.selfadjointView<Eigen::Lower>().rankUpdate(centered_, 1.0 / (line.cols() - 1));
		line_cov_.diagonal().array() += ridge;
		if (seen_ == 0)
		{
			mean_       = line_mean_;
			covariance_ = line_cov_;
		}
		else
		{
			mean_       -= (mean_ - line_mean_) * config_.momentum;
			covariance_ -= (covariance_ - line_cov_) * config_.momentum;
		}
	}

	// 对背景再次加正则项，求解 L Z = X - mean，逐列二范数即为逐像素距离。
	void Erx<>::score(Line line, std::span<double> output)
	{
		// 测从背景协方差复制和分解到分数写回，包含前代、二范数和可选标准化。
		ZoneNamed(zone, current != nullptr);
		line_cov_                    = covariance_;
		line_cov_.diagonal().array() += ridge;
		cholesky_.compute(line_cov_);
		if (cholesky_.info() != Eigen::Success)
			throw std::domain_error("ERX covariance is not positive definite");
		centered_ = line.colwise() - mean_;
		cholesky_.matrixL().solveInPlace(centered_);
		Eigen::Map<Eigen::RowVectorXd> scores{output.data(), line.cols()}; // 直接映射到调用方输出的一维行向量，每个像素对应一个距离。
		scores = centered_.colwise().norm();
		if (config_.normalise_md)
		{
			scores.array() -= scores.mean();
			scores         /= std::sqrt(scores.squaredNorm() / scores.size());
		}
	}

	// 本行先更新背景，第 buffer_len 行开始出分；预热结束后计数保持饱和。
	bool Erx<>::consume(Line line, std::span<double> output)
	{
		// 测投影后或全波段直通后的处理，包含背景更新、预热判断和出分时的 score。
		ZoneNamed(zone, current != nullptr);
		update_background(line);
		if (!seen_ || seen_ < config_.buffer_len) ++seen_;
		if (seen_ < config_.buffer_len) return false;
		score(line, output);
		return true;
	}

	// 将调用方的连续像素映射为列向量；可选稀疏乘法写入预分配投影矩阵。
	bool Erx<>::process_line(std::span<const double> input, std::span<double> output)
	{
		// 测整行检测，包含尺寸检查、输入映射、可选投影和 consume 子区间。
		ZoneNamed(zone, current != nullptr);
		if (input.size() != config_.pixels * config_.bands || output.size() != config_.pixels)
			throw std::invalid_argument("Invalid ERX line or output shape");
		// line 借用 input 的连续数据；每列是同一个像素的原始光谱。
		Eigen::Map<const Eigen::MatrixXd> line{
			input.data(), static_cast<Eigen::Index>(config_.bands),
			static_cast<Eigen::Index>(config_.pixels)
		};
		if (!config_.projection_dims) return consume(line, output);
		// 只测稀疏乘法及投影结果写回。输入映射在此前完成，背景更新在此后调用。
		{ ZoneNamedN(zoneProjection, "projection", current != nullptr); projected_.noalias() = projection_ * line; }
		return consume(projected_, output);
	}
} // namespace hyperad::profile
