"""Compare reduced and full-band ERX on labeled hyperspectral cubes."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np
import sklearn
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from threadpoolctl import threadpool_info, threadpool_limits

from detectors.erx import ERX
from test_speed.run_speed_test import git_info
from utils.simulation_core import Sampler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASETS = Path(__file__).with_name("erx_projection_datasets.yaml")
MOMENTUM = 0.1


def measure_scene(cube, labels, dims, seed, repeat, warmup):
    n_pixels, _, n_bands = cube.shape
    sampler = Sampler(cube, axis=1)
    scores = np.empty(labels.shape, dtype=np.float64)
    line_times = np.empty(labels.shape[1], dtype=np.int64)
    detector = ERX(
        n_bands=n_bands, n_pixels=n_pixels, n_projdims=dims,
        buffer_len=warmup + 1, momentum=MOMENTUM, normalise_md=True,
        random_state=seed,
    )
    for _ in range(warmup):
        detector.forward(sampler.get_sample())
    for index in range(labels.shape[1]):
        start = perf_counter_ns()
        scores[:, index] = detector.forward(sampler.get_sample())
        line_times[index] = perf_counter_ns() - start

    labels = labels.ravel()
    scores = scores.ravel()
    if not np.isfinite(scores).all():
        raise ValueError("ERX produced non-finite scores on the evaluation region.")
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    p95, p99 = np.percentile(line_times, [95, 99]) / 1000
    return {
        "repeat": repeat, "projection_seed": seed if dims is not None else "not_executed",
        "roc_auc": roc_auc_score(labels, scores),
        "average_precision": average_precision_score(labels, scores),
        "recall_at_fpr_le_1pct": tpr[np.searchsorted(fpr, 0.01, side="right") - 1],
        "line_mean_us": line_times.mean() / 1000,
        "line_p95_us": p95,
        "line_p99_us": p99,
    }


def run(args, datasets):
    started = datetime.now().astimezone()
    output = args.results_root / started.strftime("%Y-%m-%d/%H%M%S.%f")
    output.mkdir(parents=True)
    print(f"Results directory: {output.resolve()}", flush=True)
    metadata = {
        "started_at": started.isoformat(), "command": sys.argv, "git": git_info(),
        "python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__,
        "momentum": MOMENTUM, "normalise_md": True, "warmup_lines": args.warmup,
        "projection_dimensions": args.dims, "seeds": args.seeds, "blas": threadpool_info(),
        "latency_scope": "Scored lines only: sampling, ERX forward and score storage",
        "datasets": [],
    }
    rows = []
    for name, cube_path, mask_path, warmup in datasets:
        start = perf_counter_ns()
        cube = np.load(cube_path, mmap_mode="r")
        mask = np.load(mask_path, mmap_mode="r")
        if mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask[..., 0]
        if cube.ndim != 3 or mask.shape != cube.shape[:2] or cube.shape[0] < 2:
            raise ValueError(f"{name}: expected (pixels, lines, bands) and an aligned mask")
        if not np.isin(mask, [0, 1]).all() or not 0 <= warmup < cube.shape[1]:
            raise ValueError(f"{name}: use a binary mask and fewer warmup lines than scene lines")
        labels = mask[:, warmup:] == 1
        if not labels.any() or labels.all():
            raise ValueError(f"{name}: the scored region must contain both classes")
        data_prepare_ms = (perf_counter_ns() - start) / 1e6
        dimensions = [d for d in args.dims if d <= cube.shape[-1]]
        if not dimensions:
            print(f"{name}: no requested projection dimensions fit {cube.shape[-1]} bands; running full only.",
                  flush=True)
        metadata["datasets"].append({
            "name": name, "cube": str(cube_path), "mask": str(mask_path),
            "shape": cube.shape, "dtype": str(cube.dtype), "data_prepare_ms": data_prepare_ms,
            "scored_anomaly_pixels": int(labels.sum()),
            "warmup_lines": warmup, "tested_projection_dimensions": dimensions,
            "excluded_warmup_anomaly_pixels": int(mask[:, :warmup].sum()),
        })
        for dims in [*dimensions, None]:
            mode = "full" if dims is None else f"projected_{dims}"
            print(f"{name}: {mode}", flush=True)
            for repeat, seed in enumerate(args.seeds):
                metrics = measure_scene(cube, labels, dims, seed, repeat, warmup)
                rows.append({
                    "dataset": name, "mode": mode, "input_bands": cube.shape[-1],
                    "score_dims": dims if dims is not None else cube.shape[-1], **metrics,
                })
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (output / "COMPLETE").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-config", type=Path, default=DEFAULT_DATASETS)
    parser.add_argument("--datasets", nargs="+", help="Select named entries from the dataset config.")
    parser.add_argument("--scene", nargs=3, action="append", metavar=("NAME", "CUBE_NPY", "MASK_NPY"),
                        help="Use custom scenes in place of the bundled data selection.")
    parser.add_argument("--dims", type=int, nargs="+", default=list(range(108, 4, -1)),
                        help="Projection dimensions. Defaults to every integer from 108 down to 5.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--warmup", type=int, default=98, help="Number of unscored lines per scene.")
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--results-root", type=Path, default=ROOT / "test_projection/results/erx_ablation")
    args = parser.parse_args()
    if (min(args.dims) < 1 or len(set(args.dims)) != len(args.dims)
            or not all(0 <= seed < 2**32 for seed in args.seeds)
            or len(set(args.seeds)) != len(args.seeds) or args.warmup < 0 or args.blas_threads < 1):
        parser.error("Use unique positive dimensions, unique uint32 seeds, nonnegative warmup and positive BLAS threads.")
    if args.scene:
        datasets = [(name, Path(cube), Path(mask), args.warmup) for name, cube, mask in args.scene]
    else:
        try:
            config = yaml.safe_load(args.dataset_config.read_text(encoding="utf-8"))["datasets"]
            names = args.datasets or [name for name, entry in config.items() if entry.get("enabled", True)]
            datasets = [
                (name, args.dataset_config.parent / config[name]["cube"],
                 args.dataset_config.parent / config[name]["mask"],
                 config[name].get("warmup_lines", args.warmup))
                for name in names
            ]
        except (OSError, KeyError, TypeError, AttributeError, yaml.YAMLError) as error:
            parser.error(f"Invalid dataset selection or configuration: {error}")
    names = [name for name, _, _, _ in datasets]
    if not names or len(set(names)) != len(names) or any(
        not isinstance(name, str) or not name or not all(ch.isalnum() or ch in "_-" for ch in name)
        for name in names
    ):
        parser.error("Provide unique scene names containing only letters, digits, hyphens or underscores.")
    for name, cube, mask, warmup in datasets:
        if type(warmup) is not int or warmup < 0:
            parser.error(f"{name}: warmup_lines must be a nonnegative integer")
        for path in (cube, mask):
            if not path.is_file():
                parser.error(f"{name}: missing dataset file {path.resolve()}")
    with threadpool_limits(limits=args.blas_threads, user_api="blas"):
        run(args, datasets)


if __name__ == "__main__":
    main()
