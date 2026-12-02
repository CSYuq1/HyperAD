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
cpp/           C++ targets and benchmarks
python/        Python detectors, experiments, examples, and tests
data/          Shared local datasets
research/      Research notes and experiment design
images/        Figures used by this README
results/       Local experiment and benchmark results
build/         Local CMake build output
```

C++ directory and dependency rules are in [AGENTS.md](AGENTS.md).

CMake FetchContent initially clones Eigen's upstream `master` branch into the build directory.
Reloading a configured CLion profile reuses its checkout. To refresh the branch explicitly,
fetch `origin` in that checkout, check out the desired upstream revision, and rebuild.
For a first build without network access, pass
`-DFETCHCONTENT_SOURCE_DIR_EIGEN=/path/to/eigen` with an existing Eigen checkout.
In CLion, reload CMake, select **All Tests** (CTest) and click Run.
The ERX test uses the project Python environment and the RX test runs directly in C++.
For a command-line build:

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

The synchronous ERX implementation is in `cpp/src/erx/eigen_erx_detector.cpp`.
Use `hyperad::Erx<>` from `hyperad/erx/eigen_erx_detector.hpp` with one input and one score
buffer per line. `Erx<D>` checks the configured dimension and uses the same
Eigen kernels. The handwritten runtime and fixed-dimension detectors live in
`cpp/src/benchmarks/erx/` and are linked into the `hyperad_tests` executable. CMake generates its test driver.

![ERX 逐行检测流程，含背景更新、预热判断和马氏距离评分](doc/erx_flow.png)

To compare all three implementations with shared projection weights and
pixel scores from the Python reference, run:

```bash
mkdir -p results/erx
.venv/bin/python python/test_speed/verify_cpp_erx.py --compare --dims 1 5 37 --repeats 3 > results/erx/compare.csv
```

For a CLion build, pass `--binary <profile-build-dir>/hyperad_tests`.
Use `--beach` to include the first 256 lines of the local Beach dataset.
The CSV reports speedup as handwritten runtime mean latency divided by the
selected implementation's mean latency on scored lines.

### ERX sustained throughput

Running `python/test_speed/run_erx_throughput.py` with no arguments replays Beach live using
`erx_eigen_d5_lto_off_native_on`. Pass `--datasets SNP` to change the dataset.

**CLion** — Reload CMake, choose a CMake Application target such as
`erx_eigen_d20_lto_on_native_on`, then click **Run ▶**. Empty program arguments
replay Beach. For another dataset enter `--dataset Synthetic` or `--dataset SNP`.
The selected target builds on demand. Its Run console shows lines/s and spectra/s
every 256 scored lines, followed by the whole-scan average and Python parity
result. The working directory can be anywhere.

Build all 64 binaries in a single Release profile, or replace `erx_throughput_all`
with one target such as `erx_manual_d20_lto_on_native_off`.

```bash
cmake -S . -B build/throughput-clang -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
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

The scoring library exposes its API in `cpp/include/hyperad/rx/rx_threshold_scorer.hpp`
and implements the kernels in `cpp/src/rx/rx_threshold_scorer.cpp`. The benchmark entry
point, synthetic scan generator, validation and timing are separate files in
`cpp/src/benchmarks/rx/`. CMake requires ISO C++26.

The benchmark defaults to 108 bands and 640 pixels per line. Pass dimensions to change the synthetic input shape without rebuilding:

```bash
./build/hyperad_tests rx_early_exit_benchmark 13 31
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
