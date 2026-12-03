// 分块读取 NumPy 或 ENVI 高光谱数据，写出 ERX 使用的逐行回放文件。

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace
{
	namespace fs = std::filesystem;

	enum class Layout { pixel_line_band, bip, bil, bsq };

	enum class Scalar { f32, f64, i16, i32, u16 };

	struct Raster
	{
		fs::path    data;
		std::size_t lines, pixels, bands, offset;
		Layout      layout;
		Scalar      scalar;
		bool        big_endian;
	};

	struct Options
	{
		std::size_t   dims        = 0, buffer = 99;
		std::size_t   line_limit  = 0;
		std::uint64_t seed        = 23;
		double        momentum    = 0.1;
		bool          normalise   = false;
		bool          lines_first = false;
		fs::path      weights;
	};

	std::string_view trim(std::string_view value)
	{
		const auto first = value.find_first_not_of(" \t\r\n");
		if (first == value.npos) return {};
		return value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
	}

	template <class T>
	T number(std::string_view value, std::string_view name)
	{
		value = trim(value);
		if (value.empty()) throw std::invalid_argument("Missing " + std::string(name));
		T          result{};
		const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
		if (error != std::errc{} || end != value.data() + value.size())
			throw std::invalid_argument("Invalid " + std::string(name));
		return result;
	}

	std::size_t product(std::size_t a, std::size_t b)
	{
		if (b && a > std::size_t(std::numeric_limits<std::streamoff>::max()) / b)
			throw std::length_error("Raster size overflow");
		return a * b;
	}

	std::ifstream input_file(const fs::path& path)
	{
		std::ifstream input;
		input.exceptions(std::ios::badbit | std::ios::failbit);
		input.open(path, std::ios::binary);
		return input;
	}

	std::string_view npy_field(std::string_view header, std::string_view name)
	{
		const std::string key   = "'" + std::string(name) + "'";
		const auto        start = header.find(key);
		const auto        colon = start == header.npos ? header.npos : header.find(':', start + key.size());
		if (colon == header.npos) throw std::invalid_argument("Missing NPY " + std::string(name));
		return trim(header.substr(colon + 1));
	}

	Raster read_npy(const fs::path& path, bool lines_first)
	{
		auto                         input = input_file(path);
		std::array<unsigned char, 8> version{};
		input.read(reinterpret_cast<char*>(version.data()), version.size());
		if (std::string_view(reinterpret_cast<const char*>(version.data()), 6) != "\x93NUMPY" ||
		    version[6] < 1 || version[6] > 3)
			throw std::invalid_argument("Unsupported NPY header");
		const int     length_bytes = version[6] == 1 ? 2 : 4;
		std::uint32_t length       = 0;
		for (int byte = 0; byte < length_bytes; ++byte)
			length |= std::uint32_t(static_cast<unsigned char>(input.get())) << (8 * byte);
		if (length == 0 || length > 1024 * 1024)
			throw std::invalid_argument("Invalid NPY header length");
		std::string header(length, '\0');
		input.read(header.data(), header.size());
		if (!npy_field(header, "fortran_order").starts_with("False"))
			throw std::invalid_argument("NPY input must be C-contiguous");
		auto       shape = npy_field(header, "shape");
		const auto close = shape.find(')');
		if (!shape.starts_with('(') || close == shape.npos)
			throw std::invalid_argument("Invalid NPY shape");
		shape = trim(shape.substr(1, close - 1));
		std::array<std::size_t, 3> axes{};
		for (auto& axis : axes)
		{
			const auto comma = shape.find(',');
			axis             = number<std::size_t>(shape.substr(0, comma), "NPY axis");
			shape            = comma == shape.npos ? std::string_view{} : trim(shape.substr(comma + 1));
		}
		if (!shape.empty()) throw std::invalid_argument("NPY scan must have three axes");

		const auto descriptor = npy_field(header, "descr");
		if (descriptor.size() < 5 || descriptor[0] != '\'' || descriptor[4] != '\'' ||
		    std::string_view{"<>="}.find(descriptor[1]) == descriptor.npos)
			throw std::invalid_argument("Unsupported NPY dtype");
		const auto type = descriptor.substr(2, 2);
		Scalar     scalar;
		if (type == "f4") scalar = Scalar::f32;
		else if (type == "f8") scalar = Scalar::f64;
		else if (type == "i2") scalar = Scalar::i16;
		else if (type == "i4") scalar = Scalar::i32;
		else if (type == "u2") scalar = Scalar::u16;
		else throw std::invalid_argument("Unsupported NPY dtype");

		return {
			path, axes[lines_first ? 0 : 1], axes[lines_first ? 1 : 0], axes[2],
			static_cast<std::size_t>(input.tellg()),
			lines_first ? Layout::bip : Layout::pixel_line_band, scalar,
			descriptor[1] == '>' || (descriptor[1] == '=' && std::endian::native == std::endian::big)
		};
	}

	std::string lower(std::string_view value)
	{
		std::string result(value);
		std::ranges::transform(result, result.begin(), [](unsigned char c) { return std::tolower(c); });
		return result;
	}

	Raster read_envi(const fs::path& header, const fs::path& data_path)
	{
		auto input = input_file(header);
		input.exceptions(std::ios::badbit);
		std::string line;
		if (!std::getline(input, line) || lower(trim(line)) != "envi")
			throw std::invalid_argument("Invalid ENVI header");

		std::map<std::string, std::string, std::less<>> fields;
		bool                                            in_list = false;
		while (std::getline(input, line))
		{
			const auto entry = trim(line);
			if (in_list)
			{
				in_list = !entry.contains('}');
				continue;
			}
			if (entry.starts_with(';')) continue;
			const auto equals = entry.find('=');
			if (equals == entry.npos) continue;
			const auto value                             = trim(entry.substr(equals + 1));
			in_list                                      = value.starts_with('{') && !value.contains('}');
			fields[lower(trim(entry.substr(0, equals)))] = value;
		}
		const auto get = [&](std::string_view name) -> std::string_view
		{
			const auto it = fields.find(name);
			if (it == fields.end()) throw std::invalid_argument("Missing ENVI " + std::string(name));
			return it->second;
		};
		const auto interleave = lower(get("interleave"));
		Layout     layout;
		if (interleave == "bip") layout = Layout::bip;
		else if (interleave == "bil") layout = Layout::bil;
		else if (interleave == "bsq") layout = Layout::bsq;
		else throw std::invalid_argument("Unsupported ENVI interleave");

		Scalar scalar;
		switch (number<unsigned>(get("data type"), "ENVI data type"))
		{
		case 2: scalar = Scalar::i16;
			break;
		case 3: scalar = Scalar::i32;
			break;
		case 4: scalar = Scalar::f32;
			break;
		case 5: scalar = Scalar::f64;
			break;
		case 12: scalar = Scalar::u16;
			break;
		default: throw std::invalid_argument("Unsupported ENVI data type");
		}
		const auto order = number<unsigned>(get("byte order"), "ENVI byte order");
		if (order > 1) throw std::invalid_argument("ENVI byte order must be 0 or 1");
		auto data = data_path.empty() ? fs::path(header).replace_extension() : data_path;
		return {
			data, number<std::size_t>(get("lines"), "ENVI lines"),
			number<std::size_t>(get("samples"), "ENVI samples"),
			number<std::size_t>(get("bands"), "ENVI bands"),
			number<std::size_t>(get("header offset"), "ENVI header offset"),
			layout, scalar, order == 1
		};
	}

	// 每块将读取顺序转换成[扫描行, 像素, 波段]，内存开销与场景总行数无关。
	template <class Bits>
	void convert(std::istream& in, std::ostream& out, const Raster& raster, std::size_t output_lines)
	{
		const auto [data, lines, pixels, bands, offset, layout, scalar, big_endian] = raster;
		const auto stride = product(pixels, bands);
		const auto bytes = product(product(lines, stride), sizeof(Bits));
		if (offset > std::size_t(std::numeric_limits<std::streamoff>::max()) - bytes ||
		    fs::file_size(data) < offset + bytes)
			throw std::invalid_argument("Truncated raster or invalid data offset");
		constexpr std::size_t budget = 8 * 1024 * 1024;
		const auto block_lines = std::min(output_lines, std::max<std::size_t>(1, budget / sizeof(double) / stride));
		std::vector<double> output(product(block_lines, stride));
		std::vector<Bits> input(output.size());
		const bool swap = big_endian != (std::endian::native == std::endian::big);

		const auto read = [&](std::size_t element, std::span<Bits> destination)
		{
			in.seekg(static_cast<std::streamoff>(offset + element * sizeof(Bits)));
			in.read(reinterpret_cast<char*>(destination.data()), destination.size_bytes());
			if (swap)
				for (auto& bits : destination) bits = std::byteswap(bits);
		};

		const auto write_blocks = [&]<class Value>()
		{
			for (std::size_t start = 0; start < output_lines;)
			{
				const auto count = std::min(block_lines, output_lines - start);
				if (layout == Layout::pixel_line_band)
				{
					const auto slice_size = count * bands;
					for (std::size_t pixel = 0; pixel < pixels; ++pixel)
						read((pixel * lines + start) * bands,
						     std::span{input}.subspan(pixel * slice_size, slice_size));
				}
				else if (layout == Layout::bsq)
				{
					const auto slice_size = count * pixels;
					for (std::size_t band = 0; band < bands; ++band)
						read((band * lines + start) * pixels,
						     std::span{input}.subspan(band * slice_size, slice_size));
				}
				else
				{
					read(start * stride, std::span{input}.first(count * stride));
				}

				const auto copy = [&](auto index)
				{
					for (std::size_t row = 0; row < count; ++row)
						for (std::size_t pixel = 0; pixel < pixels; ++pixel)
							for (std::size_t band = 0; band < bands; ++band)
								output[(row * pixels + pixel) * bands + band] =
									std::bit_cast<Value>(input[index(row, pixel, band)]);
				};
				switch (layout)
				{
				case Layout::pixel_line_band:
					copy([&](auto row, auto pixel, auto band) { return (pixel * count + row) * bands + band; });
					break;
				case Layout::bip:
					std::transform(input.begin(), input.begin() + count * stride, output.begin(),
					               [](Bits v) { return std::bit_cast<Value>(v); });
					break;
				case Layout::bil:
					copy([&](auto row, auto pixel, auto band) { return (row * bands + band) * pixels + pixel; });
					break;
				case Layout::bsq:
					copy([&](auto row, auto pixel, auto band) { return (band * count + row) * pixels + pixel; });
					break;
				}
				out.write(reinterpret_cast<const char*>(output.data()), count * stride * sizeof(double));
				start += count;
			}
		};

		if constexpr (sizeof(Bits) == 2)
		{
			if (scalar == Scalar::i16) write_blocks.template operator()<std::int16_t>();
			else write_blocks.template operator()<std::uint16_t>();
		}
		else if constexpr (sizeof(Bits) == 4)
		{
			if (scalar == Scalar::f32) write_blocks.template operator()<float>();
			else write_blocks.template operator()<std::int32_t>();
		}
		else
		{
			write_blocks.template operator()<double>();
		}
	}

	std::vector<double> projection(const Options& config, std::size_t bands)
	{
		std::vector<double> values(product(config.dims, bands));
		if (!config.weights.empty())
		{
			if (config.dims == 0 || fs::file_size(config.weights) != product(values.size(), sizeof(double)))
				throw std::invalid_argument("Weights must contain dims × bands binary float64 values");
			auto input = input_file(config.weights);
			input.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(double));
			if (!std::ranges::all_of(values, [](double x) { return std::isfinite(x); }))
				throw std::invalid_argument("Weights contain nonfinite values");
		}
		else if (config.dims)
		{
			std::mt19937_64             engine{config.seed};
			const double                density = 1 / std::sqrt(static_cast<double>(bands));
			const double                scale   = 1 / std::sqrt(density * config.dims);
			std::bernoulli_distribution present{density}, positive{0.5};
			for (auto& value : values)
				if (present(engine)) value = positive(engine) ? scale : -scale;
		}
		return values;
	}

	void write_scan(const Raster& raster, const fs::path& dest, const Options& options)
	{
		const auto lines = options.line_limit ? options.line_limit : raster.lines;
		if (!lines || lines > raster.lines || raster.pixels < 2 || !raster.bands || lines < options.buffer ||
		    !(options.momentum >= 0 && options.momentum <= 1))
			throw std::invalid_argument("Invalid scan dimensions, buffer length or momentum");
		const auto    weights = projection(options, raster.bands);
		auto          input   = input_file(raster.data);
		std::ofstream output;
		output.exceptions(std::ios::badbit | std::ios::failbit);
		output.open(dest, std::ios::binary | std::ios::noreplace);
		try
		{
			output.imbue(std::locale::classic());
			output << lines << ' ' << raster.pixels << ' ' << raster.bands << ' ' << options.dims
				<< ' ' << options.buffer << ' ' << std::setprecision(std::numeric_limits<double>::max_digits10)
				<< options.momentum << ' ' << options.normalise << '\n';
			if (!weights.empty())
				output.write(reinterpret_cast<const char*>(weights.data()), weights.size() * sizeof(double));
			switch (raster.scalar)
			{
			case Scalar::i16:
			case Scalar::u16: convert<std::uint16_t>(input, output, raster, lines);
				break;
			case Scalar::f32:
			case Scalar::i32: convert<std::uint32_t>(input, output, raster, lines);
				break;
			case Scalar::f64: convert<std::uint64_t>(input, output, raster, lines);
				break;
			}
			output.close();
		}
		catch (...)
		{
			output.exceptions(std::ios::goodbit);
			if (output.is_open()) output.close();
			std::error_code error;
			fs::remove(dest, error);
			throw;
		}
	}

	constexpr std::string_view usage =
		"Usage: erx_convert_scan input.npy|input.hdr scan.bin [--envi-data PATH] "
		"[--npy-lines-first] [--lines N] [--dims N] [--weights PATH] [--seed N] "
		"[--buffer N] [--momentum X] [--normalise]\n";
} // namespace

int main(int argc, char** argv)
{
	try
	{
		if (argc == 2 && std::string_view{argv[1]} == "--help")
		{
			std::cout << usage;
			return 0;
		}
		if (argc < 3) throw std::invalid_argument(std::string(usage));
		const fs::path input = argv[1], output = argv[2];
		Options        options;
		fs::path       envi_data;
		for (int i = 3; i < argc; ++i)
		{
			const std::string_view flag = argv[i];
			if (flag == "--normalise") options.normalise = true;
			else if (flag == "--npy-lines-first") options.lines_first = true;
			else
			{
				if (i + 1 == argc) throw std::invalid_argument("Missing value for " + std::string(flag));
				const std::string_view value = argv[++i];
				if (flag == "--dims") options.dims = number<std::size_t>(value, flag);
				else if (flag == "--lines") options.line_limit = number<std::size_t>(value, flag);
				else if (flag == "--buffer") options.buffer = number<std::size_t>(value, flag);
				else if (flag == "--seed") options.seed = number<std::uint64_t>(value, flag);
				else if (flag == "--momentum") options.momentum = number<double>(value, flag);
				else if (flag == "--weights") options.weights = value;
				else if (flag == "--envi-data") envi_data = value;
				else throw std::invalid_argument("Unknown option " + std::string(flag));
			}
		}

		const auto extension = lower(input.extension().string());
		if (extension == ".npy" && envi_data.empty())
			write_scan(read_npy(input, options.lines_first), output, options);
		else if (extension == ".hdr" && !options.lines_first)
			write_scan(read_envi(input, envi_data), output, options);
		else
			throw std::invalid_argument("Expected an NPY cube or an ENVI header with compatible options");
		return 0;
	}
	catch (const std::exception& error)
	{
		std::cerr << "erx_convert_scan: " << error.what() << '\n';
		return 1;
	}
}
