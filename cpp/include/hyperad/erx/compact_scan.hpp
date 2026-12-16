// 存储低精度光谱，按行解码到原 ERX 的双精度接口。
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace hyperad::detail {
template<class T>
class CompactScan {
    std::vector<T> data_;
    std::vector<double> low_, step_;

public:
    // UINT8 只从预热区估计每波段范围，后续样本饱和截断。
    CompactScan(std::span<const double> scan, std::size_t bands, std::size_t warmup_values)
        : data_(scan.size()) {
        if (!bands || scan.size() % bands || warmup_values > scan.size() || warmup_values % bands)
            throw std::invalid_argument("Invalid scan shape");
        if constexpr (std::is_same_v<T, std::uint8_t>) {
            if (!warmup_values) throw std::invalid_argument("UINT8 needs calibration lines");
            low_.assign(scan.begin(), scan.begin() + bands);
            auto high = low_;
            for (std::size_t i = 0; i < warmup_values; ++i) {
                const auto b = i % bands;
                low_[b] = std::min(low_[b], scan[i]);
                high[b] = std::max(high[b], scan[i]);
            }
            for (std::size_t b = 0; b < bands; ++b)
                step_.push_back((high[b] - low_[b]) / 255);
            for (std::size_t i = 0; i < scan.size(); ++i) {
                const auto b = i % bands;
                const double q = step_[b] ? (scan[i] - low_[b]) / step_[b] : 0;
                data_[i] = static_cast<T>(std::round(std::clamp(q, 0., 255.)));
            }
        } else {
            for (std::size_t i = 0; i < scan.size(); ++i) {
                data_[i] = static_cast<T>(scan[i]);
                if (!std::isfinite(static_cast<double>(data_[i])))
                    throw std::range_error("Storage overflow");
            }
        }
    }

    // 输出一条完整扫描线，解码开销由调用方纳入计时。
    void decode(std::size_t line, std::span<double> output) const {
        if (output.empty() || line >= data_.size() / output.size())
            throw std::out_of_range("Invalid scan line");
        const T* src = data_.data() + line * output.size();
        if constexpr (std::is_same_v<T, std::uint8_t>) {
            const auto bands = low_.size();
            if (output.size() % bands) throw std::invalid_argument("Incomplete pixel");
            for (std::size_t p = 0; p < output.size(); p += bands)
                for (std::size_t b = 0; b < bands; ++b)
                    output[p + b] = low_[b] + step_[b] * src[p + b];
        } else {
            std::copy_n(src, output.size(), output.begin());
        }
    }
};
} // namespace hyperad::detail
