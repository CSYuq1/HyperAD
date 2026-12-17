# HyperAD

HyperAD is a Python project that implements various RX-based real-time anomaly detection 
algorithms designed for hyperspectral line-scan cameras. It also proposes the Exponentially moving RX
algorithm (ERX) for this task (open access article available in IEEE TGRS [here](https://ieeexplore.ieee.org/abstract/document/10847782)). An example of ERX detecting live wildfires is shown below:

<div align="center">
 <img src="images/snp_gif.gif" width="75%" alt="SNP GIF">
 <p><em>Line-by-line anomaly detection of wildfires in the Sequoia National Park. The top image is the park,
and the bottom shows ERX's detection heatmap (Garske et al. 2024).</em></p>
</div>

## Repository layout

```text
cpp/           C++ detectors, correctness tests, and performance benchmarks
python/        Python detectors, experiments, examples, and tests
data/          Shared local datasets
research/      Research notes and experiment design
images/        Figures used by this README
results/       Local experiment and benchmark results
build/         Local CMake build output
```

C++ directory and dependency rules are in [AGENTS.md](AGENTS.md).

The root CMakeLists.txt loads project options and pinned dependencies from `cmake/`. Libraries are declared next to their implementations.
Eigen is pinned to the revision verified against the sparse projection hooks. Tracy is optional.
Use `-DHYPERAD_ENABLE_TRACY=ON` for profiling or `OFF` to skip it. See [Tracy setup](cpp/README_tracy.md).
Use `-DBUILD_TESTING=OFF` to omit tests or `-DHYPERAD_BUILD_BENCHMARKS=OFF` to omit all benchmarks.
The default build still excludes performance executables.
The shared presets are `debug` and `release`. Use `cmake --preset debug`,
`cmake --build --preset debug` and `ctest --preset debug` for a Debug build.
For a first build without network access, pass
`-DFETCHCONTENT_SOURCE_DIR_EIGEN=/path/to/eigen` with an existing Eigen checkout.
In CLion, reload CMake, select **All Tests** (CTest) and click Run.
Both tests run directly in C++. The ERX test checks the warmup boundary and compares
the Eigen implementation with the handwritten baselines on a deterministic scan.
The RX test checks that all scoring paths produce the same anomaly decisions.
For a command-line build:

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

`cpp/src/erx/eigen/` contains the Eigen detector implementation.
`cpp/src/erx/baseline/` contains the fixed-dimension and runtime handwritten baselines.
Each `_tracy.cpp` file sits beside its corresponding implementation.
Use `hyperad::Erx<>` from `hyperad/erx/eigen_erx_detector.hpp` with one input and one score
buffer per line. `Erx<D>` checks the configured dimension and uses the same
Eigen kernels. The handwritten runtime and fixed-dimension baselines share
`cpp/include/hyperad/erx/erx_baseline.hpp`. Both backends use `ErxConfig`.
The fixed-dimension Eigen kernel used in throughput experiments is defined
in the Eigen detector header. Correctness tests live in `cpp/src/tests/` and
ERX performance experiments live in `cpp/src/benchmarks/erx/`. CMake generates the test
and standard replay entry points.

### ERX optimization experiments

Choose a layer first, then the optimization topic. Algorithm headers live in
[`cpp/include/hyperad/erx`](cpp/include/hyperad/erx), compiled implementations in
[`cpp/src/erx`](cpp/src/erx), benchmark entry points in
[`cpp/src/benchmarks/erx`](cpp/src/benchmarks/erx), and checks in
[`cpp/src/tests/erx`](cpp/src/tests/erx). Cross-topic checks stay at the test root.

| Topic | Scope | Benchmark targets |
| --- | --- | --- |
| [projection](cpp/src/benchmarks/erx/projection) | AOT blocking, BIL layout, parallel projection | `erx_blocks`, `erx_layout`, `erx_threads` |
| [storage](cpp/src/benchmarks/erx/storage) | Compact inputs and FP8 arithmetic | `erx_storage`, `erx_fp8` |
| [pipeline](cpp/src/benchmarks/erx/pipeline) | Double buffering, local statistics, fused SIMD scoring | `erx_pipeline`, `erx_hybrid`, `erx_local41`, `erx_fused` |
| [scheduling](cpp/src/benchmarks/erx/scheduling) | SMT layout on full scans | `erx_smt` |
| [cache](cpp/src/benchmarks/erx/cache) | Prefetch, hot windows, SMT on hot inputs and block ownership | `erx_prefetch`, `erx_cache_window`, `erx_hot_smt`, `erx_owner` |

The common throughput driver and Tracy entry point remain in [throughput](cpp/src/benchmarks/erx/throughput).
The [experiment target list](cpp/src/benchmarks/erx/CMakeLists.txt) uses explicit paths.
See [cache experiment setup](doc/erx_cache.md) for the optional cache profile and CLion arguments.

![ERX 逐行检测流程，含背景更新、预热判断和马氏距离评分](doc/erx_flow.png)

To compare all three implementations with shared projection weights and
pixel scores from the Python reference, run:

```bash
cmake --build build --target erx_replay_benchmark
mkdir -p results/erx
.venv/bin/python python/test_speed/verify_cpp_erx.py --compare --dims 1 5 37 --repeats 3 > results/erx/compare.csv
```

For a CLion build, build the `erx_replay_benchmark` target and pass
`--binary <profile-build-dir>/erx_replay_benchmark`.
Use `--beach` to include the first 256 lines of the local Beach dataset.
The CSV reports speedup as handwritten runtime mean latency divided by the
selected implementation's mean latency on scored lines.

### ERX throughput and assembly hotspots

The default throughput targets are the eight Eigen dimensions with LTO and
native CPU instructions enabled. Build once after configuring or changing
source code. The throughput and syscall scripts reuse the existing binaries.
For a fresh Clang build and a single D20 run use

```bash
cmake -S . -B build/erx-perf -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build/erx-perf --target erx_convert_scan erx_eigen_d20_lto_on_native_on
bash scripts/benchmarks/erx_throughput_batch.sh --hotspots --dataset Beach --dimensions 20 --lines 512 --repeats 5 --perf-seconds 3
```

In CLion reload CMake and run **ERX Throughput - Hotspots** for the same
experiment. Set `--build-dir` to the actual Release build if using another
profile. Use `--perf-frequency 999` to set the requested sampling rate in Hz.
On Linux x86-64 the script uses perf, its stackcollapse.py helper, readelf
and addr2line. The default DWARF sampling pass executes a copy of the timed
binary in the result directory. Keep that directory in place for perf.
Recompile explicitly after edits. Source text can drift from the sampled build.

Open `summary.csv` for median speeds. Under `profiles/Beach/20/`, start with
`hotspots.txt` for the top 20 sampled instruction addresses, inline source
locations and the instructions around the hottest address. `top.txt` lists
hits, line number in `annotated.asm`, address and instruction. `functions.txt`
ranks functions by self overhead. Sample counts can land on a nearby jump
and do not measure instruction execution counts or latency. Check the loop
around the sample for scalar (sd/ss) and packed (pd/ps) floating-point math.
To analyze an existing recording with a matching binary, run
`bash scripts/benchmarks/erx_hotspots.sh /path/to/score.perf.data`.
This regenerates the four text reports beside the recording.

### Frozen Beach projection (optional C++ AOT experiment)

Enable `HYPERAD_ERX_ENABLE_AOT` in a native build to compare two projection
loops with the original Eigen D20 target. The C++ generator freezes the
197 signed entries and exact double scale from the 108-band Beach converter
(seed 23). It emits `cpp/src/erx/aot/aot_d20.hpp` inside the build tree.
Both variants check the actual weights before warm-up and keep the two
accumulators, input layout and downstream Eigen scoring unchanged.

- `aot` lets the compiler vectorize the loop over pixels.
- `aot_pixel` uses the same generated expressions behind a single-pixel
  function boundary (GNU/Clang noinline). Check the linked instructions
  on each toolchain. Wide gather/scatter can cost more than scalar FMA.

From the repository root, use an unused scan output path for conversion.

```bash
b=build/erx-aot
cmake -S . -B "$b" -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release \
    -DHYPERAD_ENABLE_TRACY=OFF -DHYPERAD_ERX_ENABLE_AOT=ON
cmake --build "$b" -j 4 --target hyperad_tests erx_aot_validation erx_convert_scan \
    erx_eigen_d20_lto_on_native_on erx_aot_d20_lto_on_native_on erx_aot_pixel_d20_lto_on_native_on
ctest --test-dir "$b" --output-on-failure
"$b/erx_convert_scan" data/beach_dataset/beach_hsi.npy "$b/scan.bin" \
    --dims 20 --seed 23 --lines 512 --normalise
for backend in eigen aot aot_pixel; do
    "$b/throughput/erx_${backend}_d20_lto_on_native_on" "$b/scan.bin" "$b/$backend.bin"
    bash scripts/benchmarks/erx_throughput_batch.sh --build-dir "$b" --backend "$backend" \
        --dataset Beach --dimensions 20 --lines 512 --repeats 5 --hotspots --perf-seconds 2
done
cmp "$b/eigen.bin" "$b/aot.bin"
cmp "$b/eigen.bin" "$b/aot_pixel.bin"
```

The shared CLion AOT run configurations use `build/erx-aot/scan.bin` and
`--progress`. Enable the option in the chosen CMake profile and reload it.
Use the batch command without progress for timings. The byte comparisons
are a strict check for this build, floating-point contraction may differ
across compilers. CTest also checks scores with a numerical tolerance.

### ERX sustained throughput

In CLion, select **ERX Throughput - All Datasets** and click **Run**.
The shared Shell Script configuration runs in the Terminal and uses the existing
`build/erx-perf` CMake build. Set `--build-dir <configured-build>` in its script
options to use another build. The shared configuration also passes
`--perf --perf-build-dir build/erx-perf-fp` to use the existing frame-pointer
build for sampling. Build `erx_throughput_all` once in both trees before
the full sweep. Omit `--perf-build-dir` to reuse the timing build with DWARF.

This sweep uses the Eigen native/ThinLTO targets for dimensions
5, 10, 20, 30, 40, 60, 80, and full spectrum. It takes five measurements per
dataset and dimension from `scripts/benchmarks/erx_datasets.tsv`. Each scene
starts with a fresh ERX background. The script keeps one converted scan at a
time and binds the replay to the first available logical CPU by default.
It saves `runs.csv` and `summary.csv` in a dated directory under `results/erx/`.
The name uses Shanghai time followed by the scene selection, projection
selection, scan length, number of repeats, and measurement type. For example,
`2026-12-03_22-47-33_AVIRIS-NG_d20_full-scene_1-run_throughput-perf`.
The terminal and CSVs report microseconds per scored line alongside throughput.
Each round divides its total scoring time by its scored line count.
The summary includes per-scene medians and across-scene medians computed from
each round's total scored spectra divided by the sum of its scoring times.

Set the following options for a short check from the terminal or the CLion
configuration. Add `--cpu 4` to reuse the CPU from the Beach profiling run.

```bash
bash scripts/benchmarks/erx_throughput_batch.sh --dimensions 5,20 --lines 110 --repeats 2
```

Add `--perf` to collect a separate profile after the timed repeats for each
dataset and dimension. Each recording reuses the converted scan and resets the
detector before each pass. It enables sampling only for scored lines and
targets about three seconds of scored work. Use `--perf-seconds` to change the
target duration. `--perf-build-dir` selects binaries built with frame pointers.
With only `--perf`, the script uses the throughput binary and DWARF unwinding.

Find recordings and CLion snapshots under
`profiles/<dataset>/<dimension>/score.perf.data` and `score.collapsed` in the
batch result directory. `profiles.csv` reports the sample count, samples with
an ERX entry frame, and lost samples. Open each `.collapsed` file with
**Run | Open Profiler Snapshot**. Clear the profiling options in the CLion
configuration for a throughput-only sweep.

**Linux syscall latency.** Run **ERX Syscall Latency** in CLion for three
replays per scene at dimensions 5 and 20. This requires GNU awk and strace
with nanosecond output (Fedora packages `gawk` and `strace`). The script
also accepts a local `build/tools/strace`. For a short check, run

```bash
bash scripts/benchmarks/erx_syscall_latency.sh --dataset AVIRIS-NG --dimensions 20 --lines 110 --repeats 2
```

Each timestamped syscall-latency directory under `results/erx/` contains
`summary.csv` and per-case `trace.log`, `replay.log` and `calls.csv`.
The single-threaded replay marks scoring after 98 warmup lines. Marker writes
are excluded. The outside phase includes startup, input, warmup and teardown.
Durations include blocking and tracing overhead. Use the throughput run for
untraced performance. Percentiles use nearest ranks across calls from all
replays. NONE means zero scoring calls and leaves latency fields empty.
Small counts cannot establish tail latency. Incomplete batches keep a partial CSV.

Use `erx_convert_scan` to prepare a replay without Python. It converts a
three-dimensional C-order NumPy file or a paired ENVI header and raster to the
existing ERX replay format.

```bash
cmake --build build --target erx_convert_scan erx_eigen_d5_lto_on_native_on
./build/erx_convert_scan data/beach_dataset/beach_hsi.npy /tmp/beach-erx.bin --dims 5 --normalise
./build/throughput/erx_eigen_d5_lto_on_native_on /tmp/beach-erx.bin /tmp/beach-erx-scores.bin --progress
```

NumPy inputs default to `[pixels, lines, bands]`. Pass `--npy-lines-first` for
`[lines, pixels, bands]`. For ENVI, pass the `.hdr` file. The converter uses the
same path without `.hdr` as its binary raster by default. Use
`--envi-data /path/to/scene.bin` to specify another file. The converter supports
BIL, BIP, and BSQ, either byte order, and float32, float64, int16, int32, or
uint16 samples. Use `--lines 256` to replay just the first 256 lines.

Match `--dims` to the benchmark target. The default `--dims 0` uses all bands.
For projected runs, `--seed` controls the C++ projection. To replay an existing
projection, pass `--weights` with a row-major binary float64 matrix of shape
`[dims, bands]`. The converter writes a new file, so use an unused output path.
Conversion is performed in bounded blocks before replay. The current C++
throughput executable loads the entire converted scan before timing.

Running `python/test_speed/run_erx_throughput.py` with no arguments replays Beach live using
`erx_eigen_d5_lto_on_native_on`. Pass `--datasets SNP` to change the dataset.
This optional runner invokes the C++ converter and calculates Python reference scores.

**CLion** — Reload CMake, choose a CMake Application target such as
`erx_eigen_d20_lto_on_native_on`, and set its program arguments to
`/path/to/scan.bin /path/to/scores.bin --progress`. The input uses the ERX
throughput replay format and its projection dimension must match the target.
The native executable prints lines/s and spectra/s every 256 scored lines to
standard error and the total timed nanoseconds to standard output.
To prepare and replay a built-in dataset with Python parity, invoke the runner
directly with `--live /path/to/binary 20 --datasets Beach` for this target.

For the optional 64-target comparison enable `HYPERAD_ERX_FULL_MATRIX`. Build the entire matrix or replace `erx_throughput_all`
with one target such as `erx_manual_d20_lto_on_native_off`.

```bash
cmake -S . -B build/throughput-clang -DHYPERAD_ERX_FULL_MATRIX=ON -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build/throughput-clang --target erx_throughput_all -j 8
.venv/bin/python python/test_speed/run_erx_throughput.py --build build/throughput-clang
```

The Linux runner pins the process to one logical CPU (override with `--cpu`).
It checks the compile and link commands, checks every scored pixel against
Python, then times five complete replays in rotating target order.
Only the scored portion of each scan is timed. Loading data, detector
construction, the first 98 lines and score export are outside the timer.
The summary CSV records dataset, backend, projection, LTO, native, median lines/s,
parity, maximum absolute error and individual repeat rates. Convert lines/s to
spectra/s by multiplying by line width, or to equivalent microseconds/line by
dividing one million by lines/s. Defaults are five repeats, seed 23, momentum 0.1,
row normalization and absolute/relative tolerances of 1e-9.
Use the parity column to select numerically validated results. Use `--target NAME --datasets Beach` to
run a single configuration.

The matrix crosses Eigen/manual, LTO on/off, native on/off and projected
dimensions 5/10/20/30/40/60/80 or full spectrum. Projected kernels compile
the feature dimension into the matrix or array type. Full-spectrum kernels
read the band count at runtime. SNP has 13 bands, so projections above 13
expand the spectrum. Leave global CPU/LTO flags unset for this comparison.

### Eigen OpenMP throughput

Enable OpenMP in the Release build to expose the experimental Eigen targets.
The compiler needs a C++ OpenMP runtime.

```bash
cmake --preset release -DHYPERAD_ERX_ENABLE_OPENMP=ON
cmake --build --preset release --target erx_convert_scan \
    erx_eigen_d20_lto_off_native_on erx_eigen_openmp_d20_lto_off_native_on
dir=build/presets/release
"$dir/erx_convert_scan" data/beach_dataset/beach_hsi.npy "$dir/beach-d20.bin" \
    --dims 20 --normalise --buffer 99 --lines 512
for threads in 1 2 4; do
    OMP_DYNAMIC=FALSE OMP_NUM_THREADS="$threads" \
        "$dir/throughput/erx_eigen_openmp_d20_lto_off_native_on" \
        "$dir/beach-d20.bin" "$dir/scores-$threads.bin" --repeat 10
done
```

Compare the total scored nanoseconds across runs of the same binary and input.
Use direct replay with multiple CPUs available. The batch scripts pin to one CPU
by default. OpenMP sets the thread budget, and Eigen decides which operations
and input sizes use worker threads. The Beach D20 smoke test showed only one
process thread with `OMP_NUM_THREADS=4`, so check worker activity before
interpreting a throughput difference. Other projections and full spectrum
use targets such as `erx_eigen_openmp_d5_lto_off_native_on` and
`erx_eigen_openmp_full_lto_off_native_on`.

### Eigen SIMD disassembly

```bash
cmake --preset release -DHYPERAD_ERX_ANALYZE_SIMD=ON
cmake --build --preset release --target erx_simd_analysis
```

The `erx_simd_analysis` target uses GNU or LLVM `objdump` to generate demangled
disassembly in `build/presets/release/simd/Release/`. Compare the `native_off`
and `native_on` binaries with LTO off. The Release preset also writes
`compile_commands.json` to the build directory for checking the compiler flags.
The default replay uses D20. Pass `-DHYPERAD_ERX_SIMD_DIM=full` or a supported
projection dimension when configuring the build to analyze another Eigen kernel.

### ERX vectorization diagnostics

ERX builds automatically report optimization decisions in every build type.
This covers the ERX library, replay, throughput, and Tracy targets. The build
type still sets the optimization level. Use Release to study the optimized
kernel. Debug may have little vectorization information when the optimizer
does not run a pass.

GCC uses `-fopt-info-vec-loop-inline-all` for vectorization, loop optimization,
and inlining remarks, and `-fdump-tree-vect-details` for detailed vectorizer
analysis. Clang reports successful and missed transformations and analysis for
loop vectorization, SLP, loop unrolling, and inlining using `-Rpass`,
`-Rpass-missed`, and `-Rpass-analysis`. The same pass filter applies to the
optimization records. `-g` provides source locations. Linux LTO executables
also report optimization decisions made during linking.
[GCC developer options](https://gcc.gnu.org/onlinedocs/gcc/Developer-Options.html) ·
[Clang optimization reports](https://clang.llvm.org/docs/UsersManual.html#options-to-emit-optimization-reports)

In CLion, use the existing profile and build the ERX target you want to inspect.
To capture the build output from a terminal, run the following from the repository root.

```bash
set -o pipefail
dir=build/presets/release
cmake --preset release &&
    cmake --build --preset release --target erx_eigen_d20_lto_on_native_on 2>&1 |
    tee "$dir/vectorization.log"
```

Add `--clean-first` to the build command to capture all compilations again. An
incremental build reports only rebuilt commands. `tee` preserves the raw output,
and Bash `pipefail` propagates build failure even when the log was written.
Look for GCC `*.vect` and Clang `*.opt.yaml` beside the object files. With LTO,
also check `$dir/throughput/` for GCC `*.ltrans*.vect` or Clang `*-opt.ld.yaml*`.

| What to inspect | Search with `rg -in 'PATTERN' "$dir/vectorization.log"` |
| --- | --- |
| Successful transformations | `optimized:.*vectoriz\|vectorized loop\|SLP vectorized with` |
| Missed transformations | `missed:\|not vectorized\|cannot (SLP )?vectorize\|failed` |
| Widths | `(16\|32\|64) byte vectors\|vectorization width:\|VF[:=]` |
| Dependencies and control flow | `dependen\|alias\|reorder\|control flow\|branch` |
| Memory access and cost | `stride\|strided\|gather\|scatter\|non.?consecutive\|not profitable\|not beneficial\|cost model\|too small` |
| ERX and Eigen locations | `cpp/(src/erx\|include/hyperad/erx\|src/benchmarks/erx)/\|/Eigen/src/` |

Clang's loop width is a lane count. For `double`, widths 2, 4, and 8 correspond
to 128, 256, and 512 bits.
The interleave count is separate. GCC reports many widths in bytes.

Loop diagnostics explain how the compiler transforms iterations. SLP diagnostics
explain how it groups operations within a basic block. Eigen's Packet Math also
expresses SIMD directly, and those operations can survive when the compiler
reports a missed loop transformation. Inspect the actual profiled symbol with
`objdump -d -C "$dir/throughput/erx_eigen_d20_lto_on_native_on"` or CLion's assembly
view. Check XMM/YMM/ZMM register widths together with the opcode. For example,
`vaddpd` operates on packed doubles, `vaddsd` operates on a scalar double, and
`vfmadd*pd` is packed FMA. Look for scalar or masked tails and scalar work inside
the hot loop. Use the runtime profile to rank candidates. Report counts are
static compiler decisions, and vector width alone cannot establish speedup.

### Profile a throughput target on Linux

In CLion, create a **CMake Application** configuration for the executable
you want to profile, for example `erx_eigen_d20_lto_on_native_on`. Set the
arguments to `scan.bin scores.bin --repeat 50`, using a replay file with the
matching dimension. Each repeat starts with a fresh detector and
reuses the loaded scan. The executable prints the sum of the scored times.

For a recording limited to scored lines, use `perf record` with profiling
initially disabled. The executable enables and disables it around each scored
pass. The example assumes a prebuilt 20-dimensional target and replay file:

```bash
fifo_dir=$(mktemp -d)
mkfifo "$fifo_dir/control" "$fifo_dir/ack"
perf record --no-buildid-cache -e cpu-clock:u -F 999 --call-graph dwarf,32768 \
    --delay=-1 --control="fifo:$fifo_dir/control,$fifo_dir/ack" -o d20.perf.data -- \
    ./build/throughput-clang/throughput/erx_eigen_d20_lto_on_native_on scan.bin scores.bin \
    --repeat 50 --perf-control "$fifo_dir/control" "$fifo_dir/ack"
perf script -i d20.perf.data -s "$(perf --exec-path)/scripts/python/stackcollapse.py" > d20.collapsed
rm "$fifo_dir/control" "$fifo_dir/ack"
rmdir "$fifo_dir"
```

Open the `.collapsed` file with **Run | Open Profiler Snapshot** in CLion.
Record each dimension separately. Measure reported throughput in separate
unprofiled runs to exclude sampling overhead.
If DWARF stacks stop inside an Eigen kernel with a large stack workspace,
use a separate profiling build with `-fno-omit-frame-pointer` and, for Clang,
`-mno-omit-leaf-frame-pointer`, then record with `--call-graph fp`.

The scoring library exposes its API in `cpp/include/hyperad/rx/rx_threshold_scorer.hpp`
and implements the kernels in `cpp/src/rx/rx_threshold_scorer.cpp`.
The performance benchmark in `cpp/src/benchmarks/rx/` and the decision test in
`cpp/src/tests/rx/` share the synthetic scan generator in `cpp/src/fixtures/rx/`.

The benchmark defaults to 108 bands and 640 pixels per line. Pass dimensions to change the synthetic input shape without rebuilding:

```bash
cmake --build build --target rx_early_exit_benchmark
./build/rx_early_exit_benchmark 13 31
```

When using the library, construct `hyperad::rx::Scorer` with the input
band count. Pass a row-major Cholesky factor, a pixel-major scan line,
and one output byte per pixel. Line width can change between calls.
Use a new scorer when the band count changes so its scratch buffers fit
the new factor.

## Contents
1. [Introduction](#introduction)
2. [Quickstart](#quickstart)
3. [Datasets](#datasets)
4. [Paper Experiments](#experiments)
5. [Cite this Work](#citing)

## Introduction <a name="introduction"></a>

Line-scan cameras capture one line of pixels at a time, and require the motion of an attached platform 
such as a drone, aircraft, or satellite to collect an image. They are an affordable way of collecting
hyperspectral images with high spectral and spatial resolutions.
<p align="center">
 <img src="images/linescan.png" alt="Line-scanning (Garske et al. 2025)" width="528" height="300" >
</p>
<p align="center">
 <em>A line-scan camera capturing one line of pixels at a time as it’s platform (e.g., a drone) moves 
     over the area of interest. These lines form a hyperspectral image, or datacube, with the depth dimension 
     b representing the spectral bands for each pixel (Garske et al. 2025).</em>
</p>



## Quickstart <a name="quickstart"></a>

The original project used Python 3.9. This checkout is configured for **Python 3.15**
and modern NumPy 2.5 / SciPy / scikit-learn, including Numba 0.68.1 or newer in the
0.68 series. It runs on the CPU; CUDA and a discrete GPU are not required.

1. From the repository root, synchronize the project environment with
[uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked --python 3.15
```

Dependencies are declared in `pyproject.toml` and their exact versions are recorded
in `uv.lock`. The project is installed in editable mode, so experiment scripts can
import `detectors` and `utils` without setting `PYTHONPATH`.

Alternatively, use pip in a Python 3.15 virtual environment:

```bash
python3.15 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`requirements.txt` installs this same project and its declared dependencies; it no
longer pins the original Python 3.9-era packages. The exact lock applies to the uv
workflow. In an IDE, select `.venv/bin/python` as the project interpreter.

2. Run the quickstart example, which uses generated data:

```bash
uv run --locked python python/0_quickstart_example.py
```

3. A real-time example script is also available to visualise how ERX could run in practice.
To run this script use the code below. Note that by default a generated dataset is used, but a filepath
to one of the other datasets can also be used (or a custom np.array dataset with shape n_pixels, n_lines, 
n_bands):
```bash
uv run --locked python python/1_real_time_example.py
```

The visual examples require an interactive Matplotlib backend (for example Tk on
the desktop). For a headless environment, run the synthetic compatibility checks:

```bash
uv run --locked python -m unittest discover -s python/tests -v
```

These checks cover all detector classes, Numba compilation, numerical agreement of
the ERX distance calculation, current ROC thresholds, and the real-time plotting
loop, plus threshold-search aggregation and the no-projection speed plot. They do
not download datasets or reproduce the paper's accuracy/speed results.

Detector smoke checks use synthetic values in the original speed test's
0--10,000 range. The unchanged LBL-AD implementation can produce non-finite scores
on small, zero-centered, unit-scale inputs; passing these checks does not establish
numerical robustness across input normalizations.

Modern-library adjustments: threshold-integral metrics use `np.trapezoid` and omit
scikit-learn's infinite ROC sentinel before normalizing thresholds, preserving the
original integration order for finite inputs. A constant threshold range returns
zero. The plotting example keeps finite color limits during initialization and
draws the final partial group of lines.

The threshold-search runner uses ERX's current score-only interface; candidate
thresholds are applied during aggregation. The projection speed plot maps a null
projection dimension (no SRP) to the input band count.


## Datasets <a name="datasets"></a>
Three annotated datasets are openly available [here](https://zenodo.org/doi/10.5281/zenodo.13370799) in .npy format (height, width, channels for image files, and height, width for masks):
### Beach dataset - a natural coastal area with a variety of human-made anomalies present :car:
![Beach RGB](images/beach_rgb.png)
![Beach Ground Truth](images/beach_gt.png)
### Synthetic dataset - a constructed dataset using pixels sampled from AVIRIS with anomalous targets :dart:
![Synthetic False Colour](images/synthetic_rgb.png)
![Synthetic Ground Truth](images/synthetic_gt.png)
### Sequoia National Park dataset - a national park with live wildfires present :fire: This image is Sentinel-2 data extracted using sentinelhub.
![SNP False Colour](images/snp_rgb.png)
![SNP Ground Truth](images/snp_gt.png)

## Paper Experiments <a name="experiments"></a>
The experiments simulate a line-scan camera by feeding each image dataset one line of pixels at a time 
to each detection algorithm. The simulation consists of two objects:
 - A sampler, which is used to store a hyperspectral image dataset and feed it line-by-line to the detector
 - A detector, which is the anomaly detection algorithm that processes each line.

The simulator is in `python/utils/simulation_core.py` and the detection
algorithms are in `python/detectors/`.

Five experiments are contained in their own folders under `python/`:
 1) test_speed - Tests the speed of the algorithms over increasing band/channel numbers.
 2) test_detection - Gets AUC of the algorithms for a given dataset.
 3) test_projection - An ablation study of sparse random projection.
 4) test_momentum - An ablation study of the exponentially moving mean and covariance.
ERX is evaluated for different momentum values, and when the component is removed.
 5) [TBC] threshold_gridsearch - finds optimal thresholds for each dataset. Still being updated.

You can run the speed test right away as it uses generated data. First navigate to the speed test
directory:
```
cd python/test_speed
```
Then run the test and visualise the results:
```bash
uv run --project ../.. --locked python run_speed_test.py
uv run --project ../.. --locked python show_speed_results.py
```

Speed runs are saved under `python/test_speed/results/YYYY-MM-DD/HHMMSS.microseconds/`
with a configuration snapshot and run metadata. The plotting command reads the
latest completed run by default. Use `show_speed_results.py --run results/<date>/<run-id>`
to plot a specific run. Its CSV and PNG are saved with that run.

Matching RX Baseline timings are reused automatically when there are enough
saved repetitions. The runner checks the input dimensions and generation
settings, RX Baseline settings, implementation, and runtime environment.
Registered legacy results are retained as historical references with an
unrecorded seed and runtime environment. Reused timings identify their original
result file. Run `run_speed_test.py --refresh-rx-baseline` when you need a fresh
measurement of the baseline.

New speed runs also save each scored line's `forward()` time. To measure
software replay latency at a fixed input rate, add `--line-rate 500` for 500
lines per second. Use `--config PATH` to select a smaller configuration for
short runs. Each simulated line has a scheduled arrival time. The schedule
continues independently of the detector, so a detector that falls behind
accumulates waiting time.

`show_speed_results.py` writes `latency_results.csv` with P50, P95, P99 and the
sample count for each model and input size. The measurements are in milliseconds.

- `forward` measures the detector call for inputs that produced scores.
- `start_lag` measures the time from the current input's scheduled arrival
  until the replay starts reading it, including scheduler jitter.
- `line_to_score` measures the time from the **scored line's** scheduled
  arrival until its score is ready. It includes waiting, reading the input
  and any lookahead in lines required by the detector's line offset.

The last two metrics require a line rate. The latency summary pools scored
samples across repetitions and excludes warm-up inputs that produced no
score. The throughput report still uses the mean `forward()` time across
all inputs. A reused result with only average timings has no latency
percentiles. Fixed-rate replay uses baseline samples measured at that rate.
These synthetic runs measure software time through score output. Measuring
defect-to-alarm time requires a defect arrival timestamp and the alarm output.

Run each experiment **from its own directory**: configuration and `results/` paths
are relative to the working directory. With an activated pip environment, replace
`uv run --project ../.. --locked python` with `python`. The default speed experiment
is a full comparison and may take substantial time and memory.

For the other experiments download the datasets from [here](https://zenodo.org/doi/10.5281/zenodo.13370799)
and put them in the repository's `data/` folder. Update the experiment YAML file's
`HSI_DIR` and `MASK_DIR` relative to the repository root. For example:

```bash
cd python/test_detection
uv run --project ../.. --locked python run_detection_test.py
uv run --project ../.. --locked python show_detection_results.py
```

Detection runs save all enabled detectors' results and a configuration snapshot
under `python/test_detection/results/YYYY-MM-DD/HHMMSS.ffffff/`. The plotting script
defaults to the latest completed run and writes its CSVs and plots into that
run's directory. Use `show_detection_results.py --run-dir results/<date>/<time>`
to select an earlier run.

To measure the effect of ERX projection dimensions on both accuracy and latency,
run this command from the repository root:

```bash
uv run --locked python -m test_projection.run_erx_projection_ablation
```

The experiment replays Beach, Synthetic, and SNP with the same ERX settings
within each scene. It tests every integer projection dimension from 108 down
to 5, within each scene's input band count. A separate full-band control
bypasses projection. Projected modes use three fixed seeds by default.
Each scene starts with a fresh background and uses the same evaluation region
for every mode. Use `--datasets beach` to run only Beach or `--seeds 0` for a
single-seed sweep.

Results are written to `python/test_projection/results/erx_ablation/<date>/<time>/`.
`metrics.csv` is the only CSV. It reports ROC-AUC, average precision, recall
at an empirical FPR at most 1%, and mean, P95 and P99 latency per replay.
Latency covers sampling, ERX scoring and score storage on scored lines.
Configure scenes in `python/test_projection/erx_projection_datasets.yaml` or pass
`--dataset-config PATH` to select a separate manifest. Paths in the manifest
are relative to its location. Use cube axes `(pixels, lines, bands)` and an
aligned binary mask. The ABU and HAD100 entries are templates to enable after
adding the corresponding NPY files. For short scenes, set `warmup_lines` and
check that anomalies remain in the scored region. The default is 98 warmup
lines. Use `--scene NAME CUBE.npy MASK.npy` to run a scene directly.

Please feel free to raise any issues with this guide or the code in general.

## Cite this Work <a name="citing"></a>
If you use this repository or the datasets please cite this [article](https://arxiv.org/abs/2408.14947): 
```
@article{garske2025erx,
  author={Garske, Samuel and Evans, Bradley and Artlett, Christopher and Wong, K. C.},
  journal={IEEE Transactions on Geoscience and Remote Sensing}, 
  title={ERX: A Fast Real-Time Anomaly Detection Algorithm for Hyperspectral Line Scanning}, 
  year={2025},
  volume={63},
  number={5503617},
  pages={1-17},
  doi={10.1109/TGRS.2025.3532225}}

```

If you use the beach dataset please consider citing the following paper as well:
```
@article{mao2022openhsi,
  title={OpenHSI: A complete open-source hyperspectral imaging solution for everyone},
  author={Mao, Yiwei and Betters, Christopher H and Evans, Bradley and Artlett, Christopher P and Leon-Saval, Sergio G and Garske, Samuel and Cairns, Iver H and Cocks, Terry and Winter, Robert and Dell, Timothy},
  journal={Remote Sensing},
  volume={14},
  number={9},
  pages={2244},
  year={2022},
  publisher={MDPI}
}
```
