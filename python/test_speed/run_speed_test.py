import argparse
import csv
from datetime import datetime
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import pickle
import platform
import subprocess
import sys
from time import perf_counter, sleep

import numpy as np
import scipy
from threadpoolctl import threadpool_info
from tqdm import tqdm
import yaml
from utils.simulation_core import Sampler, DetectionSimulator
from detectors import rx_baseline, rt_ck_rxd, rx_bil, cdlss_ad, lbl_ad
from detectors.erx_profiled import ProfiledERX


ERX_CSV_FIELDS = (
    "repeat", "line_index", "has_score", "forward_ns",
    "projection_validation_ns", "projection_matmul_ns", "line_mean_ns",
    "line_covariance_ns", "background_update_ns",
    "center_ns", "cholesky_ns", "solve_ns", "distance_norm_ns", "normalization_ns",
    "unattributed_ns",
)


def baseline_settings(config: dict):
    buffer_len = config["rx_baseline"]["buffer_len"]
    return {
        "buffer_len": buffer_len,
        "line_offset": buffer_len // 2,
        "normalise_md": config["rx_baseline"]["normalise_md"],
    }


def baseline_key(config: dict):
    simulator = sys.modules[DetectionSimulator.__module__]
    return {
        "detector": baseline_settings(config),
        "source_hashes": {
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in (Path(rx_baseline.__file__), Path(simulator.__file__))
        },
        "input": {
            "generator": "RandomState.rand * 10000",
            "seed": config.get("RANDOM_SEED", 0),
            "dtype": np.dtype(int).name,
        },
        "environment": {
            "host": platform.node(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "blas": [
                {name: pool.get(name) for name in ("prefix", "version", "num_threads", "architecture")}
                for pool in threadpool_info() if pool["user_api"] == "blas"
            ],
        },
    }


def git_info():
    repo_dir = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_dir, text=True, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status.strip())}


def reusable_runs(results_root: Path, key: dict, line_rate):
    measured = []
    legacy = []
    legacy_key = {name: value for name, value in key.items() if name != "environment"}
    for metadata in sorted(results_root.glob("????-??-??/*/run.json"), reverse=True):
        try:
            info = json.loads(metadata.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if info.get("line_rate_hz") != line_rate:
            continue
        if line_rate is None and info.get("legacy_baseline_key") == legacy_key:
            legacy.append((metadata.parent, "legacy"))
        elif info.get("baseline_key") == key:
            measured.append((metadata.parent, "measured"))
    return measured + legacy


def find_cached_baseline(runs, filename, params, repeats):
    for run_dir, kind in runs:
        path = run_dir / filename
        if not path.is_file():
            continue
        try:
            with path.open("rb") as file:
                result = pickle.load(file)
        except (OSError, EOFError, pickle.UnpicklingError):
            continue
        # 直接引用实测来源，避免把多次引用同一批计时当作独立实测。
        if result["params"] != params or result.get("rx_baseline_source"):
            continue
        times = result["time"].get("rx_baseline", [])
        if len(times) >= repeats and all(np.isfinite(t) and t > 0 for t in times[:repeats]):
            latency = result.get("latency", {}).get("rx_baseline", [])
            return times[:repeats], latency[:repeats], {"kind": kind, "file": str(path.resolve())}
    return None, [], None


def measure_lines(sampler, detector, line_rate=None, *, erx_rows=None):
    """测量单次扫描回放的平均服务时间和有输出的逐行延迟。"""
    sampler.reset()
    detector.reset()
    line_offset = getattr(detector, "line_offset", 0)
    service_total = 0.0
    latency = {"forward": []}
    if line_rate is not None:
        latency.update(start_lag=[], line_to_score=[])

    indices = tqdm(range(sampler.len), disable=line_rate is not None)
    epoch = perf_counter()
    for index in indices:
        if line_rate is not None:
            # 到达时间独立于处理完成时间，处理不过来时延迟会逐行累积。
            arrival = epoch + index / line_rate
            remaining = arrival - perf_counter()
            if remaining > 0:
                sleep(remaining)
            service_start = perf_counter()

        line = sampler.get_sample()
        if erx_rows is not None:
            stage_times = {}
        forward_start = perf_counter()
        if erx_rows is None:
            score = detector.forward(line)
        else:
            score = detector.forward_profiled(line, stage_times=stage_times)
        finished = perf_counter()
        forward_seconds = finished - forward_start
        service_total += forward_seconds

        if erx_rows is not None:
            forward_ns = round(forward_seconds * 1e9)
            erx_rows.append({
                "line_index": index, "has_score": int(score is not None),
                "forward_ns": forward_ns, **stage_times,
                "unattributed_ns": forward_ns - sum(stage_times.values()),
            })

        if score is not None:
            latency["forward"].append(forward_seconds)
            if line_rate is not None:
                # 有行偏移的检测器在当前调用中返回较早一行的分数。
                scored_arrival = epoch + (index - line_offset) / line_rate
                latency["start_lag"].append(service_start - arrival)
                latency["line_to_score"].append(finished - scored_arrival)

    return service_total / sampler.len, latency


def get_speed_results(config: dict, *, results_root=Path("results"), refresh_rx_baseline=False,
                      line_rate=None):
    """运行测速并返回本次结果目录。"""
    if line_rate is not None and (not np.isfinite(line_rate) or line_rate <= 0):
        raise ValueError("Line rate must be a finite positive number.")
    results_root = Path(results_root)
    now = datetime.now().astimezone()
    run_dir = results_root / now.strftime("%Y-%m-%d/%H%M%S.%f")
    key = baseline_key(config)
    n_repeats = config["N_REPEATS"]
    prior_runs = []
    if config["rx_baseline"]["include"] and not refresh_rx_baseline:
        prior_runs = reusable_runs(results_root, key, line_rate)
    run_dir.mkdir(parents=True)
    (run_dir / "config_speed.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    run_info = {
        "started_at": now.isoformat(), "command": sys.argv, "git": git_info(),
        "baseline_key": key, "line_rate_hz": line_rate,
    }
    (run_dir / "run.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    print(f"Results directory: {run_dir}")

    dimensions = [dict.fromkeys(config[field]) for field in ("N_PIXELS", "N_LINES", "N_BANDS")]
    for n_pixels, n_lines, n_bands in itertools.product(*dimensions):
        params = {"n_pixels": n_pixels, "n_lines": n_lines, "n_bands": n_bands}
        filename = f"results_{n_pixels}pixels_{n_lines}lines_{n_bands}bands.pkl"
        speed_dict = {}
        latency_dict = {}
        baseline_source = None
        detector_dict = {}

        if config["rx_baseline"]["include"]:
            cached, cached_latency, baseline_source = find_cached_baseline(
                prior_runs, filename, params, n_repeats
            )
            if cached is None:
                detector_dict["rx_baseline"] = rx_baseline.RXBaseline(
                    n_bands=n_bands, n_pixels=n_pixels, **baseline_settings(config)
                )
            else:
                speed_dict["rx_baseline"] = cached
                latency_dict["rx_baseline"] = cached_latency
                print(f"Reusing RX Baseline ({baseline_source['kind']}): {baseline_source['file']}")

        # 配置 RT-CK-RXD 检测器
        if config["rt_ck_rxd"]["include"]:
            rt_ck_rxd_detector = rt_ck_rxd.RT_CK_RXD(n_bands=n_bands,
                                                     n_pixels=n_pixels,
                                                     buffer_len=config["rt_ck_rxd"]["buffer_len"],
                                                     normalise_md=config["rt_ck_rxd"]["normalise_md"])
            detector_dict["rt_ck_rxd"] = rt_ck_rxd_detector

        # 配置 RX-BIL 检测器
        if config["rx_bil"]["include"]:
            rx_bil_detector = rx_bil.RX_BIL(n_bands=n_bands,
                                            n_pixels=n_pixels,
                                            buffer_len=config["rx_bil"]["buffer_len"],
                                            pixel_dropout=config["rx_bil"]["pixel_dropout"],
                                            normalise_md=config["rx_bil"]["normalise_md"])
            detector_dict["rx_bil"] = rx_bil_detector

        # 配置 CDLSS-AD 检测器
        if config["cdlss_ad"]["include"]:
            cdlss_ad_detector = cdlss_ad.CDLSS_AD(n_bands=n_bands,
                                                  n_pixels=n_pixels,
                                                  buffer_len=config["cdlss_ad"]["buffer_len"],
                                                  normalise_md=config["cdlss_ad"]["normalise_md"])
            detector_dict["cdlss_ad"] = cdlss_ad_detector

        # 配置 LBL-AD 检测器
        if config["lbl_ad"]["include"]:
            lbl_ad_detector = lbl_ad.LblAD(n_bands=n_bands,
                                           n_pixels=n_pixels,
                                           buffer_len=config["lbl_ad"]["buffer_len"],
                                           pca_dims=config["lbl_ad"]["pca_dims"],
                                           normalise_md=config["lbl_ad"]["normalise_md"])
            detector_dict["lbl_ad"] = lbl_ad_detector

        # 配置 ERX 检测器
        if config["erx"]["include"]:
            erx_detector = ProfiledERX(
                n_bands=n_bands,
                n_pixels=n_pixels,
                buffer_len=config["erx"]["buffer_len"],
                n_projdims=config["erx"]["projected_dimensions"],
                momentum=config["erx"]["momentum"],
                normalise_md=config["erx"]["normalise_md"],
            )
            detector_dict["erx"] = erx_detector

        if detector_dict:
            seed = config.get("RANDOM_SEED", 0)
            rng = np.random.RandomState(seed)
            line_sampler = Sampler(
                array=(rng.rand(n_pixels, n_lines, n_bands) * 10000).astype(int), axis=1
            )
            np.random.seed(seed)

        print(f"Detectors being evaluated for {n_pixels} pixels, {n_lines} lines, and {n_bands} bands.")
        for model_name, detector in detector_dict.items():
            processing_time_list = []
            latency_repeats = []
            erx_repeats = [] if model_name == "erx" else None
            print(f"Evaluating {model_name}...")
            for _ in range(n_repeats):
                if erx_repeats is None:
                    seconds_per_line, latency = measure_lines(line_sampler, detector, line_rate)
                else:
                    rows = []
                    seconds_per_line, latency = measure_lines(
                        line_sampler, detector, line_rate, erx_rows=rows
                    )
                    erx_repeats.append(rows)
                processing_time_list.append(seconds_per_line)
                latency_repeats.append(latency)

            if erx_repeats is not None:
                csv_path = run_dir / f"erx_stages_{n_pixels}pixels_{n_lines}lines_{n_bands}bands.csv"
                pending_csv = csv_path.with_suffix(".csv.tmp")
                with pending_csv.open("w", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(
                        file, fieldnames=ERX_CSV_FIELDS, restval="not_executed"
                    )
                    writer.writeheader()
                    for repeat, rows in enumerate(erx_repeats):
                        writer.writerows({"repeat": repeat, **row} for row in rows)
                pending_csv.replace(csv_path)

            speed_dict[model_name] = processing_time_list
            latency_dict[model_name] = latency_repeats
            print(f"Processing capacity from forward time: {1 / np.mean(processing_time_list)} lps.")

        result = {
            "params": params, "time": speed_dict, "rx_baseline_source": baseline_source,
            "latency": latency_dict, "line_rate_hz": line_rate,
        }
        pending = run_dir / f"{filename}.tmp"
        with pending.open("wb") as file:
            pickle.dump(result, file)
        pending.replace(run_dir / filename)

    (run_dir / "COMPLETE").touch()
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Run the hyperspectral line-scan speed benchmark.")
    parser.add_argument("--config", type=Path, default=Path("config_speed.yaml"), help="Benchmark configuration.")
    parser.add_argument("--refresh-rx-baseline", action="store_true", help="Measure RX Baseline again.")
    parser.add_argument("--line-rate", type=float, help="Replay inputs at this line rate in Hz.")
    parser.add_argument("--erx-only", action="store_true", help="Run only ERX with the configured dimensions.")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if args.erx_only:
        for name in ("rx_baseline", "rt_ck_rxd", "rx_bil", "cdlss_ad", "lbl_ad", "erx"):
            config[name]["include"] = name == "erx"

    get_speed_results(config, refresh_rx_baseline=args.refresh_rx_baseline, line_rate=args.line_rate)


if __name__ == "__main__":
    main()
