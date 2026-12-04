// Tracy 版 Eigen ERX，保留行级分位数及稀疏投影内部埋点。
#pragma once
#include "hyperad/erx/erx_config.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>
#ifdef TRACY_ENABLE
#include <tracy/Tracy.hpp>
#endif
namespace hyperad::profile {
using Clock = std::chrono::steady_clock;
inline constexpr std::array names{
	"process_line", "projection", "line_mean", "center_line", "rankUpdate",
	"update_background", "LLT_compute", "center_background", "solveInPlace", "norm", "normalize",
	"scaleAndAddTo", "generic_product_impl::run", "sparse_time_dense_product",
	"sparse_time_dense_product_impl::run"
};
inline constexpr std::array column_names{"runCol", "runColImpl"};
using Column           = std::array<long long, 2>;
inline thread_local Column* columns = nullptr;
using Row              = std::array<long long, names.size()>;
inline thread_local Row* current    = nullptr;
#ifdef TRACY_ENABLE
#define ERX_HOOK(i) ZoneNamedN(zone, ::hyperad::profile::names[i], ::hyperad::profile::current != nullptr)
#else
// Each scope records inclusive elapsed time into a preallocated slot.
struct Timer
{
	long long*        slot;
	Clock::time_point start = Clock::now();

	~Timer()
	{
		if (slot) *slot = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
	}
};

#define ERX_HOOK(i) ::hyperad::profile::Timer timer{::hyperad::profile::current ? &(*::hyperad::profile::current)[i] : nullptr}
#endif
// These hooks are expanded only in the private SparseDenseProduct.h.
#define ERX_LINE_ZONE(i) ERX_HOOK(i)
#ifdef TRACY_ENABLE
#define ERX_COL_ZONE(i,c) ZoneNamedN(column_zone, ::hyperad::profile::column_names[i], ::hyperad::profile::current != nullptr)
#else
#define ERX_COL_ZONE(i,c) ::hyperad::profile::Timer column_timer{::hyperad::profile::current ? &::hyperad::profile::columns[c][i] : nullptr}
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
			ERX_HOOK(0);
			const Eigen::Index pixels = config_.pixels; // 当前行包含的像素数。
			if (input.size() != config_.pixels * config_.bands || output.size() != config_.pixels)
				throw std::invalid_argument("Invalid ERX line size");
			{
				ERX_HOOK(1);
				projected_.noalias() = projection_ * Eigen::Map<const Eigen::MatrixXd>{
					                       input.data(), static_cast<Eigen::Index>(config_.bands), pixels
				                       };
			}
			Mean line_mean;
			{
				ERX_HOOK(2);
				line_mean = projected_.rowwise().mean();
			}
			{
				ERX_HOOK(3);
				centered_ = projected_.colwise() - line_mean;
			}
			{
				ERX_HOOK(4);
				line_cov_.setZero();
				line_cov_.template selfadjointView<Eigen::Lower>().rankUpdate(centered_, 1.0 / (pixels - 1));
			}
			constexpr double ridge = 1e-5;
			{
				ERX_HOOK(5);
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
				ERX_HOOK(6);
				line_cov_                    = covariance_;
				line_cov_.diagonal().array() += ridge;
				factor_.compute(line_cov_);
				if (factor_.info() != Eigen::Success) throw std::domain_error("ERX Cholesky failed");
			}
			{
				ERX_HOOK(7);
				centered_ = projected_.colwise() - mean_;
			}
			{
				ERX_HOOK(8);
				factor_.matrixL().solveInPlace(centered_);
			}
			Eigen::Map<Eigen::RowVectorXd> scores{output.data(), pixels};
			{
				ERX_HOOK(9);
				scores = centered_.colwise().norm();
			}
			if (config_.normalise_md)
			{
				ERX_HOOK(10);
				scores.array() -= scores.mean();
				scores         /= std::sqrt(scores.squaredNorm() / pixels);
			}
			return true;
		}
};
} // namespace hyperad::profile::detail
#undef ERX_HOOK
#undef ERX_LINE_ZONE
#undef ERX_COL_ZONE
