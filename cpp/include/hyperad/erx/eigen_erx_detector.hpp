#pragma once

#include "hyperad/erx/erx_config.hpp"

#include <Eigen/Cholesky>
#include <Eigen/SparseCore>
#include <span>
#include <stdexcept>

namespace hyperad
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
} // namespace hyperad
