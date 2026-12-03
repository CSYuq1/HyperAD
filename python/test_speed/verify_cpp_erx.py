"""用 Python ERX 校验同步回放，所有配置成功后向标准输出写一份汇总 CSV。"""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from detectors.erx import ERX

SEED = 23
ATOL = 1e-9
RTOL = 1e-9


def scan_converter(build):
    """返回与回放程序同一构建目录里的 C++ 转换工具。"""
    converter = build / ("erx_convert_scan.exe" if platform.system() == "Windows" else "erx_convert_scan")
    if not converter.is_file():
        subprocess.run(["cmake", "--build", build, "--target", "erx_convert_scan"], check=True,
                       stdout=sys.stderr)
    return converter


def convert_replay(converter, source, dest, shape, dims, warmup, momentum, normalise, weights,
                   *, lines_first=False, limit=None):
    """交给 C++ 写回放文件，Python 参考实现从同一份逐行数据读取。"""
    cmd = [converter, source, dest, "--dims", str(dims or 0),
           "--buffer", str(warmup), "--momentum", str(momentum)]
    if normalise:
        cmd.append("--normalise")
    if lines_first:
        cmd.append("--npy-lines-first")
    if limit is not None:
        cmd.extend(["--lines", str(limit)])
    if dims:
        matrix = dest.with_suffix(".weights")
        weights.tofile(matrix)
        cmd.extend(["--weights", matrix])
    dest.unlink(missing_ok=True)
    subprocess.run(cmd, check=True)
    with dest.open("rb") as stream:
        stream.readline()
        offset = stream.tell() + weights.nbytes
    return np.memmap(dest, dtype=np.float64, mode="r", offset=offset, shape=shape)


def verify(binary, converter, name, scan, dims, warmup, normalise, repeats, compare):
    """共享双精度扫描线和 Python 权重；逐行检查状态、预热输出及每个像素的距离。"""
    if isinstance(scan, Path):
        pixels, _, bands = np.load(scan, mmap_mode="r").shape
        shape = (256, pixels, bands)
    else:
        shape = scan.shape
    lines, pixels, bands = shape
    momentum = 0.1
    reference = ERX(bands, pixels, warmup, dims, momentum, normalise, random_state=SEED)
    weights = np.empty((0, bands))
    if dims is not None:
        weights = np.ascontiguousarray(reference.random_projector.components_.toarray(), dtype=np.float64)
    variants = ["eigen", "baseline_runtime"] if compare else ["eigen"]
    if compare and 1 <= (dims or bands) <= 200:
        variants.append("baseline_fixed")
    timings = {variant: [] for variant in variants}
    last_scores = {}
    with TemporaryDirectory() as tmp:
        source, result = Path(tmp) / "scan.bin", Path(tmp) / "scores.bin"
        if isinstance(scan, Path):
            scan = convert_replay(converter, scan, source, shape, dims, warmup, momentum, normalise,
                                  weights, limit=lines)
        else:
            fixture = Path(tmp) / "scan.npy"
            np.save(fixture, scan)
            scan = convert_replay(converter, fixture, source, shape, dims, warmup, momentum, normalise,
                                  weights, lines_first=True)
        with np.errstate(invalid="ignore"):
            expected = [reference.forward(line) for line in scan]
        ready = np.array([row is not None for row in expected])
        target = np.stack([row for row in expected if row is not None])
        input_hash = sha256(scan).hexdigest()
        del scan
        for repeat in range(repeats):
            # 轮换起始实现；各实现读取同一份输入和投影权重。
            start = repeat % len(variants)
            for variant in variants[start:] + variants[:start]:
                subprocess.run([binary, variant, source, result], check=True)
                with result.open("rb") as stream:
                    produced = np.fromfile(stream, dtype=np.uint8, count=lines)
                    elapsed_us = np.fromfile(stream, dtype=np.float64, count=lines)
                    scores = np.fromfile(stream, dtype=np.float64).reshape(lines, pixels)
                if not np.array_equal(produced, ready):
                    raise ValueError(f"{name}/{variant}/{dims}: unexpected scoring boundary")
                if np.any(scores[~ready] != -12345.0):
                    raise ValueError(f"{name}/{variant}/{dims}: output changed during warmup")
                actual = scores[ready]
                close = np.isclose(actual, target, atol=ATOL, rtol=RTOL, equal_nan=True)
                if not close.all():
                    line, pixel = np.argwhere(~close)[0]
                    raise ValueError(f"{name}/{variant}/{dims}: line {np.flatnonzero(ready)[line]}, "
                                     f"pixel {pixel}: {actual[line, pixel]} vs {target[line, pixel]}")
                timings[variant].append(elapsed_us.copy())
                last_scores[variant] = actual

    results = []
    for variant in variants:
        actual = last_scores[variant]
        times = timings[variant]
        error = np.abs(actual - target)
        finite = error[np.isfinite(error)]
        all_latency = np.concatenate(times)
        scored_latency = np.asarray(times)[:, ready].ravel()
        row = dict(dataset=name, lines=lines, pixels=pixels, bands=bands, projection=dims or "full",
                    buffer_len=warmup, momentum=momentum, normalise=int(normalise), scored_lines=ready.sum(),
                    scored_pixels=target.size, nan_pixels=np.isnan(target).sum(),
                    max_abs_error=finite.max() if finite.size else "", mean_abs_error=finite.mean() if finite.size else "",
                    atol=ATOL, rtol=RTOL, repeats=repeats, all_mean_us=all_latency.mean(),
                    all_p95_us=np.percentile(all_latency, 95), all_p99_us=np.percentile(all_latency, 99),
                    scored_mean_us=scored_latency.mean(), scored_p95_us=np.percentile(scored_latency, 95),
                    scored_p99_us=np.percentile(scored_latency, 99),
                    input_sha256=input_hash, weights_sha256=sha256(weights).hexdigest())
        if compare:
            row["implementation"] = variant
            baseline = np.asarray(timings["baseline_runtime"])[:, ready].mean()
            row["scored_mean_speedup"] = baseline / row["scored_mean_us"]
        results.append(row)
    return results


def verify_replays():
    """生成固定种子的输入，可追加 Beach 前 256 行；每次从全新检测器开始回放。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/erx_replay_benchmark")
    parser.add_argument("--compare", action="store_true", help="轮换比较 Eigen 与手写动态、静态基准")
    parser.add_argument("--dims", type=int, nargs="+", metavar="D",
                        help="要比较的投影维数，支持 1 到 200，例如 --dims 2 37 200")
    parser.add_argument("--beach", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.dims and any(d < 1 or d > 200 for d in args.dims):
        parser.error("--dims requires dimensions in 1..200")
    dimensions = list(dict.fromkeys(args.dims or (1, 3, 5)))
    binary = args.binary.resolve()
    rng = np.random.default_rng(SEED)
    scan = rng.normal(size=(160, 96, max(16, max(dimensions))))
    scan += np.linspace(0, 3, len(scan))[:, None, None]
    cases = [("synthetic", scan, dims, warmup, normalise)
             for dims in (None, *dimensions) for normalise in (False, True)
             for warmup in (1, 7)]
    # 小幅值使正则项主导打分，重复波段检验秩亏协方差。
    tiny = np.repeat(scan[:10, :, :1] * 1e-3, 3, axis=2)
    cases.append(("rank_deficient", tiny, None, 3, False))
    cases.append(("zero_variance", np.zeros((3, 8, 2)), None, 1, True))
    if args.beach:
        beach = ROOT / "data/beach_dataset/beach_hsi.npy"
        for dims in (dimensions if args.dims or args.compare else (5,)):
            cases.append(("beach_first256", beach, dims, 99, True))

    build = next(parent for parent in binary.parents if (parent / "CMakeCache.txt").is_file())
    converter = scan_converter(build)
    compiler = next(line.split("=", 1)[1] for line in (build / "CMakeCache.txt").read_text().splitlines()
                    if line.startswith("CMAKE_CXX_COMPILER:"))
    meta = dict(run_utc=datetime.now(timezone.utc).isoformat(), seed=SEED, dtype="float64",
                git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
                binary_sha256=sha256(binary.read_bytes()).hexdigest(), build=build.name,
                compiler=subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
                python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                command=shlex.join(sys.orig_argv))
    with threadpool_limits(limits=1):
        results = [row | meta for case in cases
                   for row in verify(binary, converter, *case, args.repeats, args.compare)]
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    verify_replays()
