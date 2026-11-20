#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
constexpr int bands{108};
constexpr int pixels{640};
constexpr int lines{96};
constexpr int lanes{16};
constexpr int repeats{5};
constexpr float threshold{160.0F};
constexpr unsigned seed{20261120};
using Clock = std::chrono::steady_clock;
using Factor = std::array<float, bands * bands>;
using Decisions = std::array<bool, pixels>;

struct Result {
    bool alarm;
    int components;
};

template <int checkpoint>
Result score_pixel(const float* spectrum, const Factor& factor) {
    std::array<float, bands> whitened{};
    float squared_distance{};
    for (int i = 0; i < bands; ++i) {
        const float* row = &factor[i * bands];
        float residual{spectrum[i]};
        for (int j = 0; j < i; ++j) {
            residual -= row[j] * whitened[j];
        }
        whitened[i] = residual / row[i];
        squared_distance += whitened[i] * whitened[i];
        if constexpr (checkpoint > 0) {
            if ((i + 1) % checkpoint == 0 && squared_distance > threshold) {
                return {true, i + 1};
            }
        }
    }
    return {squared_distance > threshold, bands};
}

template <int checkpoint>
void score_line(const float* line, const Factor& factor, Decisions& out) {
    for (int pixel = 0; pixel < pixels; ++pixel) {
        out[pixel] = score_pixel<checkpoint>(line + pixel * bands, factor).alarm;
    }
}

void score_line_simd(const float* line, const Factor& factor, Decisions& out) {
    static_assert(pixels % lanes == 0);
    for (int block = 0; block < pixels; block += lanes) {
        std::array<std::array<float, lanes>, bands> whitened{};
        std::array<float, lanes> squared_distance{};
        for (int i = 0; i < bands; ++i) {
            const float* row = &factor[i * bands];
            auto& residual = whitened[i];
            for (int lane = 0; lane < lanes; ++lane) {
                residual[lane] = line[(block + lane) * bands + i];
            }
            for (int j = 0; j < i; ++j) {
                for (int lane = 0; lane < lanes; ++lane) {
                    residual[lane] -= row[j] * whitened[j][lane];
                }
            }
            for (int lane = 0; lane < lanes; ++lane) {
                residual[lane] /= row[i];
                squared_distance[lane] += residual[lane] * residual[lane];
            }
        }
        for (int lane = 0; lane < lanes; ++lane) {
            out[block + lane] = squared_distance[lane] > threshold;
        }
    }
}

Factor make_factor() {
    Factor factor{};
    for (int i = 0; i < bands; ++i) {
        factor[i * bands + i] = 0.8F + 0.006F * i;
        for (int j = 0; j < i; ++j) {
            factor[i * bands + j] = 0.12F / (1 + i - j);
        }
    }
    return factor;
}

std::vector<float> make_input(const Factor& factor, double prevalence, int defect_band) {
    std::mt19937 rng{seed};
    std::normal_distribution<float> gaussian{};
    std::bernoulli_distribution defective{prevalence};
    std::vector<float> input(lines * pixels * bands);
    for (int pixel = 0; pixel < lines * pixels; ++pixel) {
        std::array<float, bands> whitened{};
        for (auto& component : whitened) {
            component = gaussian(rng);
        }
        if (defective(rng)) {
            whitened[defect_band] += 18.0F;
        }
        for (int i = 0; i < bands; ++i) {
            float value{};
            for (int j = 0; j <= i; ++j) {
                value += factor[i * bands + j] * whitened[j];
            }
            input[pixel * bands + i] = value;
        }
    }
    return input;
}

void validate(const std::vector<float>& input, const Factor& factor) {
    Decisions reference{};
    Decisions simd{};
    std::int64_t checked_components{};
    int alarms{};
    int early_alarms{};
    for (int line = 0; line < lines; ++line) {
        const float* start = input.data() + line * pixels * bands;
        score_line<0>(start, factor, reference);
        score_line_simd(start, factor, simd);
        for (int pixel = 0; pixel < pixels; ++pixel) {
            const Result early = score_pixel<8>(start + pixel * bands, factor);
            if (early.alarm != reference[pixel] || reference[pixel] != simd[pixel]) {
                throw std::runtime_error("RX decisions disagree");
            }
            alarms += early.alarm;
            early_alarms += early.components < bands;
            checked_components += early.components;
        }
    }
    std::cout << "decisions=" << lines * pixels << " mismatches=0 alarms=" << alarms
              << " early_alarms=" << early_alarms
              << " mean_components=" << double(checked_components) / (lines * pixels)
              << '\n';
}

void benchmark(const std::vector<float>& input, const Factor& factor) {
    using Scorer = void (*)(const float*, const Factor&, Decisions&);
    constexpr std::array<Scorer, 3> methods{score_line<0>, score_line<8>, score_line_simd};
    constexpr std::array<std::string_view, 3> names{"scalar_full", "checkpoint8", "simd_full"};
    std::array<std::vector<double>, methods.size()> times{};
    std::array<int, methods.size()> alarm_counts{};
    Decisions out{};
    for (int mode = 0; mode < int(methods.size()); ++mode) {
        times[mode].reserve(repeats * lines);
        for (int line = 0; line < 8; ++line) {
            methods[mode](input.data() + line * pixels * bands, factor, out);
        }
    }
    for (int repeat = 0; repeat < repeats; ++repeat) {
        for (int order = 0; order < int(methods.size()); ++order) {
            const int mode{(repeat + order) % int(methods.size())};
            for (int line = 0; line < lines; ++line) {
                const float* start = input.data() + line * pixels * bands;
                const auto begin = Clock::now();
                methods[mode](start, factor, out);
                const auto end = Clock::now();
                times[mode].push_back(std::chrono::duration<double, std::micro>(end - begin).count());
                alarm_counts[mode] += std::count(out.begin(), out.end(), true);
            }
        }
    }
    for (int mode = 0; mode < int(methods.size()); ++mode) {
        auto& samples = times[mode];
        std::sort(samples.begin(), samples.end());
        const auto quantile = [&](double fraction) {
            return samples[std::size_t(std::ceil(samples.size() * fraction)) - 1];
        };
        const double rate{1e6 * samples.size() / std::accumulate(samples.begin(), samples.end(), 0.0)};
        std::cout << names[mode] << " line_us_p50=" << quantile(.50)
                  << " p95=" << quantile(.95) << " p99=" << quantile(.99)
                  << " lines/s=" << rate << " spectra/s=" << rate * pixels
                  << " alarms=" << alarm_counts[mode] << '\n';
    }
}
}

int main() {
    const Factor factor{make_factor()};
    std::cout << std::fixed << std::setprecision(3)
              << "seed=" << seed << " bands=" << bands << " pixels=" << pixels
              << " lines=" << lines << " repeats=" << repeats << " threshold=" << threshold << '\n';
    for (double prevalence : {0.001, 0.5}) {
        for (int defect_band : {0, bands - 1}) {
            std::cout << "\nprevalence=" << prevalence << " changed_whitened_component="
                      << defect_band + 1 << '\n';
            const auto input = make_input(factor, prevalence, defect_band);
            validate(input, factor);
            benchmark(input, factor);
        }
    }
}
