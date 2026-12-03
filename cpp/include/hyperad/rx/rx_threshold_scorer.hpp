// 声明 RX 阈值评分接口，供调用方用背景的 Cholesky 因子计算逐像素告警。

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hyperad::rx
{
	// 这些 span 只引用调用方的数据，底层缓冲区必须在调用期间保持有效。
	using CholeskyFactor = std::span<const float>;
	using Spectrum = std::span<const float>;
	using Line = std::span<const float>;
	using Decisions = std::span<std::uint8_t>;

	struct Decision
	{
		bool alarm;  // 已求得的距离平方严格超过阈值时为真。
		std::size_t components;  // 作出判定前实际求解的白化分量数。
	};

	// 波段数决定工作缓冲区大小，行宽可以随调用变化。
	// 工作缓冲区会被评分覆盖，并发处理时每条流使用自己的 Scorer。
	class Scorer
	{
	public:
		// 按 bands 创建并预分配工作区。波段数为零或 bands² 溢出时抛出 invalid_argument。
		explicit Scorer(std::size_t bands);

		// 计算单像素判定和已求解的分量数，每 8 个分量检查一次是否已超过阈值。
		// spectrum 必须恰好有 bands 个值，factor 必须有 bands² 个值。
		[[nodiscard]] Decision score_pixel_checkpoint8(
			Spectrum spectrum, CholeskyFactor factor, float threshold);

		// line 按像素存放，此函数族要求同一像素的各波段连续。
		// factor 是按行存储的下三角因子 L，对角线必须为正。
		// 若背景模型含均值，调用方先中心化。threshold 比较的是距离平方。
		// out 每个像素占一个字节，输出 0 或 1。
		// 算完每个像素的全部分量后再判定，作为完整评分的参照。
		void score_line_scalar(Line line, CholeskyFactor factor, float threshold, Decisions out);

		// 对每个像素按 8 个分量检查部分和，超过阈值时提前写入异常判定。
		void score_line_checkpoint8(Line line, CholeskyFactor factor, float threshold, Decisions out);

		// 成块计算多个像素的完整距离，行尾不足一块的部分交给标量路径。
		void score_line_simd(Line line, CholeskyFactor factor, float threshold, Decisions out);

	private:
		static constexpr std::size_t lanes = 16;  // 一次并行处理的像素数；不足一块的行尾使用标量路径。

		// 检查因子存储长度是否与当前波段数匹配。
		void check_factor(CholeskyFactor factor) const;

		// 检查因子、输入和输出长度是否匹配，失败时抛出 invalid_argument。
		void check_line(Line line, CholeskyFactor factor, Decisions out) const;

		std::size_t bands_;  // 每个像素的光谱长度，也决定下三角因子的阶数。
		std::vector<float> scalar_scratch_;  // 单个像素的白化分量，逐波段前代时复用。
		std::vector<std::array<float, lanes>> simd_scratch_;  // 第一维是波段，第二维是像素块内的 lane，便于连续访问。
	};
}
