// Beach 固定形状 NPY v1 文件读写，派生文件不覆盖已有数据。
#pragma once
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <type_traits>
#include <stdexcept>
#include <string>
#include <vector>

namespace hyperad::beach {
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
inline constexpr std::size_t lines = 3072, pixels = 452, bands = 108;
inline constexpr auto stride = pixels * bands;
inline constexpr auto original = "(452, 3072, 108)";
inline constexpr auto bil = "(3072, 108, 452)";

// 项目内只支持原始 Beach 的 C 顺序 FP32 和对应的 FP8 字节流。
template<class T>
std::string header(const std::string& shape) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, std::uint8_t>);
    std::string h{"\x93NUMPY\x01\x00\x76\x00", 10};
    h += "{'descr': '";
    h += sizeof(T) == 4 ? "<f4" : "|u1";
    h += "', 'fortran_order': False, 'shape': " + shape + ", }";
    h.resize(127, ' ');
    return h + '\n';
}

// 严格核对本实验的头部和文件长度，防止混用两种布局。
template<class T>
std::vector<T> read(const std::filesystem::path& path, const std::string& shape) {
    std::ifstream f{path, std::ios::binary};
    f.exceptions(std::ios::failbit | std::ios::badbit);
    std::string h(128, '\0');
    f.read(h.data(), h.size());
    if (h != header<T>(shape) || std::filesystem::file_size(path) != h.size() + lines * stride * sizeof(T))
        throw std::runtime_error("Unexpected Beach NPY layout: " + path.string());
    std::vector<T> data(lines * stride);
    f.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(T));
    return data;
}

// 使用独占创建，写入失败时报告错误。
template<class T>
void write(const std::filesystem::path& path, const std::string& shape, const std::vector<T>& data) {
    if (data.size() != lines * stride) throw std::invalid_argument("Invalid Beach raster size");
    std::ofstream f{path, std::ios::binary | std::ios::noreplace};
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f << header<T>(shape);
    f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
    f.close();
}
} // namespace hyperad::beach
