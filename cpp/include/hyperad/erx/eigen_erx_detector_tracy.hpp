// Tracy 版 Eigen ERX，保留行级分位数及稀疏投影内部埋点。
#pragma once
#include "hyperad/erx/erx_config.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
#ifdef TRACY_ENABLE
#include <tracy/Tracy.hpp>
#endif
namespace hyperad::profile {
using Clock = std::chrono::steady_clock;
// 槽位顺序也是逐行 CSV 的列顺序，标签沿用已有的输出格式。
enum class RowPhase : std::size_t
{
	process_line, projection, line_mean, center_line, rank_update,
	update_background, llt_compute, center_background, solve_in_place, norm, normalize,
	scale_and_add_to, product_run, sparse_dense_product, sparse_dense_run, count
};
enum class ColumnPhase : std::size_t { run_col, run_col_impl, count };

inline constexpr std::array names{
	"process_line", "projection", "line_mean", "center_line", "rankUpdate",
	"update_background", "LLT_compute", "center_background", "solveInPlace", "norm", "normalize",
	"scaleAndAddTo", "generic_product_impl::run", "sparse_time_dense_product",
	"sparse_time_dense_product_impl::run"
};
inline constexpr std::array column_names{"runCol", "runColImpl"};
static_assert(names.size() == std::to_underlying(RowPhase::count));
static_assert(column_names.size() == std::to_underlying(ColumnPhase::count));
using Column           = std::array<long long, column_names.size()>;
inline thread_local Column* columns = nullptr;
using Row              = std::array<long long, names.size()>;
inline thread_local Row* current    = nullptr;
#ifndef TRACY_ENABLE
// 分位数模式在作用域结束时将总耗时写入对应的预分配槽位。
struct Timer
{
	explicit Timer(RowPhase phase)
		: slot(current ? &(*current)[std::to_underlying(phase)] : nullptr)
	{
	}

	Timer(ColumnPhase phase, std::size_t column)
		: slot(current ? &columns[column][std::to_underlying(phase)] : nullptr)
	{
	}

	~Timer()
	{
		if (slot) *slot = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
	}

private:
	long long*        slot;
	Clock::time_point start = Clock::now();
};
#endif
} // namespace hyperad::profile
#include <Eigen/Cholesky>
#include <Eigen/SparseCore>
namespace hyperad::profile
{
	template <std::size_t Dimensions = std::dynamic_extent>
	class Erx;

	template <>
	class Erx<std::dynamic_extent>
	{
		public:
			// 为一条流分配工作区；固定权重按 [投影维数, 波段数] 行优先传入，空权重按 seed 生成。
			// config 指定行宽、维数与更新规则；weights 只在构造期间借用。
			explicit Erx(ErxConfig config, std::span<const double> weights = {});

			// 消费一行像素优先的有限光谱；output 为独立的行宽大小缓冲区。
			// 预热返回 false 并保留 output；出分时写完整距离，可选按总体标准差标准化。
			[[nodiscard]] bool process_line(std::span<const double> input, std::span<double> output);

		private:
			using Line = Eigen::Ref<const Eigen::MatrixXd>;
			// 当前行按列存放像素，计算样本协方差并初始化或更新背景。
			void update_background(Line line);
			// 对更新后的背景分解，将本行全部像素作为右端项一起求解。
			void score(Line line, std::span<double> output);
			// 消费已投影或全波段直通的矩阵视图，统一处理预热边界。
			bool consume(Line line, std::span<double> output);

			ErxConfig                                                  config_;     // 此检测器保存的一份配置，适用于整条输入流。
			std::size_t                                                seen_ = 0;   // 预热计数；0 表示尚未初始化背景，达到出分条件后饱和。
			Eigen::SparseMatrix<double, Eigen::RowMajor, Eigen::Index> projection_; // 压缩存储的投影矩阵，每行对应一个输出分量，每列对应一个输入波段。
			Eigen::MatrixXd                                            projected_;  // 本行投影结果，按像素连续存放各个有效分量。
			Eigen::MatrixXd                                            centered_;   // 与本行投影数据同形；先存中心化光谱，求解时原地改写为白化光谱。
			Eigen::MatrixXd                                            covariance_; // 背景样本协方差的 EMA，分解时只读取下三角。
			Eigen::MatrixXd                                            line_cov_;   // 下三角保存本行样本协方差；评分时复用为待分解的背景协方差副本。
			Eigen::VectorXd                                            mean_;       // 背景均值，每个有效分量一个值，跨行更新。
			Eigen::VectorXd                                            line_mean_;  // 本行所有像素的均值向量，长度为有效分量数。
			Eigen::LLT<Eigen::MatrixXd>                                cholesky_;   // 复用的 LLᵀ 分解对象，提供下三角因子 L 用于整行求解。
	};

	// 静态配置沿用相同的 Eigen 后端，构造时核对输入配置中的有效维数。
	template <std::size_t Dimensions>
	class Erx : public Erx<>
	{
		public:
			// 检查配置后构造检测器，投影矩阵的所有权、输入与输出约束同运行时版本。
			explicit Erx(ErxConfig config, std::span<const double> weights = {})
				: Erx<>(checked(config), weights)
			{
			}

		private:
			// 直通时检查原始波段数，投影时检查目标维数。
			static ErxConfig checked(ErxConfig config)
			{
				if (config.projection_dims.value_or(config.bands) != Dimensions)
					throw std::invalid_argument("ERX configuration differs from static dimension");
				return config;
			}
	};
} // namespace hyperad::profile
namespace hyperad::profile::detail {
template <int D>
class FixedEigenErx
{
	using Line       = Eigen::Matrix<double, D, Eigen::Dynamic>;
	using Covariance = Eigen::Matrix<double, D, D>;
	using Mean       = Eigen::Matrix<double, D, 1>;
	ErxConfig                                    config_;                // 当前流的行宽、波段数与更新规则。
	Eigen::SparseMatrix<double, Eigen::RowMajor> projection_;            // D 行，每列对应一个输入波段。
	Line                                         projected_, centered_;  // 每列一个像素；中心化工作区还用于原地前代。
	Mean                                         mean_;                  // 跨行背景均值。
	Covariance                                   covariance_, line_cov_; // 背景及单行工作矩阵，只使用下三角。
	Eigen::LLT<Covariance>                       factor_;                // 背景的下三角分解。
	std::size_t                                  seen_ = 0;              // 已消费的行数。

	public:
		// 输入文件已校验尺寸；weights 为 Python 的 D × bands 行优先投影矩阵。
		FixedEigenErx(ErxConfig config, std::span<const double> weights)
			: config_(config), projected_(D, config.pixels), centered_(D, config.pixels)
		{
			if (config.projection_dims != D || weights.size() != D * config.bands)
				throw std::invalid_argument("Fixed projection shape mismatch");
			using Weights = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
			projection_   = Eigen::Map<const Weights>{
				weights.data(), D, static_cast<Eigen::Index>(config.bands)
			}.sparseView();
		}

		// 处理连续的像素光谱，预热完成后写出逐像素马氏距离。
		bool process_line(std::span<const double> input, std::span<double> output)
		{
			// 整行检测的总耗时，从尺寸检查到写完分数并返回，包含下面各子区间。
			// 回放器在预热结束后才启用记录，读文件和构造检测器在区间外。
#ifdef TRACY_ENABLE
			ZoneNamedN(zone, "process_line", ::hyperad::profile::current != nullptr);
#else
			Timer timer{RowPhase::process_line};
#endif
			const Eigen::Index pixels = config_.pixels; // 当前行包含的像素数。
			if (input.size() != config_.pixels * config_.bands || output.size() != config_.pixels)
				throw std::invalid_argument("Invalid ERX line size");
			{
				// 测输入映射和整行稀疏随机投影，结束时 projected_ 已写完。
				// 包含 Eigen 内部的乘法分派和逐像素计算。
#ifdef TRACY_ENABLE
				ZoneNamedN(zone, "projection", ::hyperad::profile::current != nullptr);
#else
				Timer timer{RowPhase::projection};
#endif
				projected_.noalias() = projection_ * Eigen::Map<const Eigen::MatrixXd>{
					                       input.data(), static_cast<Eigen::Index>(config_.bands), pixels
				                       };
			}
			Mean line_mean;
			{
				// 测本行各投影分量跨像素求均值，结果写入 line_mean。
#ifdef TRACY_ENABLE
				ZoneNamedN(zone, "line_mean", ::hyperad::profile::current != nullptr);
#else
				Timer timer{RowPhase::line_mean};
#endif
				line_mean = projected_.rowwise().mean();
			}
			{
				// 测每个像素减去本行均值，生成用于估计样本协方差的中心化矩阵。
#ifdef TRACY_ENABLE
				ZoneNamedN(zone, "center_line", ::hyperad::profile::current != nullptr);
#else
				Timer timer{RowPhase::center_line};
#endif
				centered_ = projected_.colwise() - line_mean;
			}
			{
				// 测协方差工作区清零和下三角秩更新，包含按像素数减一做样本协方差缩放。
#ifdef TRACY_ENABLE
				ZoneNamedN(zone, "rankUpdate", ::hyperad::profile::current != nullptr);
#else
				Timer timer{RowPhase::rank_update};
#endif
				line_cov_.setZero();
				line_cov_.template selfadjointView<Eigen::Lower>().rankUpdate(centered_, 1.0 / (pixels - 1));
			}
			constexpr double ridge = 1e-5;
			{
				// 测样本协方差对角正则化、已处理行计数，以及背景均值和协方差的初始化或指数滑动更新。
#ifdef TRACY_ENABLE
				ZoneNamedN(zone, "update_background", ::hyperad::profile::current != nullptr);
#else
				Timer timer{RowPhase::update_background};
#endif
				line_cov_.diagonal().array() += ridge;
				if (seen_++ == 0)
				{
					mean_       = line_mean;
					covariance_ = line_cov_;
				}
				else
				{
					mean_       -= (mean_ - line_mean) * config_.momentum;
					covariance_ -= (covariance_ - line_cov_) * config_.momentum;
				}
			}
			if (seen_ < config_.buffer_len) return false;
			{
				// 测复制背景协方差、加对角正则项、Cholesky 分解和返回状态检查。
#ifdef TRACY_ENABLE
				ZoneNamedN(zone, "LLT_compute", ::hyperad::profile::current != nullptr);
#else
				Timer timer{RowPhase::llt_compute};
#endif
				line_cov_                    = covariance_;
				line_cov_.diagonal().array() += ridge;
				factor_.compute(line_cov_);
				if (factor_.info() != Eigen::Success) throw std::domain_error("ERX Cholesky failed");
			}
			{
				// 测各像素减去更新后的背景均值，为评分准备右端项。
#ifdef TRACY_ENABLE
				ZoneNamedN(zone, "center_background", ::hyperad::profile::current != nullptr);
#else
				Timer timer{RowPhase::center_background};
#endif
				centered_ = projected_.colwise() - mean_;
			}
			{
				// 测下三角前代求解，将中心化数据原地替换为白化结果。
#ifdef TRACY_ENABLE
				ZoneNamedN(zone, "solveInPlace", ::hyperad::profile::current != nullptr);
#else
				Timer timer{RowPhase::solve_in_place};
#endif
				factor_.matrixL().solveInPlace(centered_);
			}
			Eigen::Map<Eigen::RowVectorXd> scores{output.data(), pixels};
			{
				// 测各白化像素的二范数，并将马氏距离写入输出缓冲区。
#ifdef TRACY_ENABLE
				ZoneNamedN(zone, "norm", ::hyperad::profile::current != nullptr);
#else
				Timer timer{RowPhase::norm};
#endif
				scores = centered_.colwise().norm();
			}
			if (config_.normalise_md)
			{
				// 仅在启用标准化时记录。测本行分数减均值、求总体标准差和原地缩放。
#ifdef TRACY_ENABLE
				ZoneNamedN(zone, "normalize", ::hyperad::profile::current != nullptr);
#else
				Timer timer{RowPhase::normalize};
#endif
				scores.array() -= scores.mean();
				scores         /= std::sqrt(scores.squaredNorm() / pixels);
			}
			return true;
		}
};
} // namespace hyperad::profile::detail
