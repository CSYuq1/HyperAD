"""用同一份 Python 权重和参考分数测量 C++ ERX 的持续吞吐量。"""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits
from verify_cpp_erx import ROOT, ERX, ATOL, RTOL, SEED, convert_replay, scan_converter

DIMS = (5, 10, 20, 30, 40, 60, 80, 0)
DATA = {"Beach": "beach_dataset/beach_hsi.npy", "Synthetic": "synthetic_dataset/synthetic_hsi.npy",
        "SNP": "snp_dataset/snp_msi_float32.npy"}


def check_flags(command, lto, native, *, link=False):
    """检查实际编译及链接命令，拒绝全局注入的冲突配置。"""
    flags = shlex.split(command)
    lto_flags = [f for f in flags if f.startswith("-flto") or f == "-fno-lto"]
    if bool(lto_flags) != lto or any(f == "-fno-lto" for f in lto_flags):
        raise ValueError(f"LTO flags conflict: {command}")
    if not link:
        arch = [f for f in flags if f.startswith("-march=")]
        if arch != (["-march=native"] if native else []):
            raise ValueError(f"CPU flags conflict: {command}")
    return " ".join(f for f in flags if f.startswith(("-O", "-g", "-m", "-f", "-std=", "-D")))


def target_matrix(build, selected):
    """从构建树核对每个目标的所有编译单元和最终链接命令。"""
    commands = json.loads((build / "compile_commands.json").read_text())
    cache = dict(line.split("=", 1) for line in (build / "CMakeCache.txt").read_text().splitlines()
                 if "=" in line and not line.startswith(("#", "//")))
    generator = cache["CMAKE_GENERATOR:INTERNAL"]
    for dim, backend, lto, native in product(DIMS, ("eigen", "manual"), ("off", "on"), ("off", "on")):
        name = f"erx_{backend}_{'d' + str(dim) if dim else 'full'}_lto_{lto}_native_{native}"
        if selected and name != selected:
            continue
        exe = build / "throughput" / name
        if not exe.is_file():
            raise FileNotFoundError(f"Build target {name} first")
        entries = [e for e in commands if f"CMakeFiles/{name}.dir/" in e["command"]]
        if not entries:
            raise ValueError(f"Missing compile commands for {name}")
        compiler = shlex.split(entries[0]["command"])[0]
        compile_flags = sorted({check_flags(e["command"], lto == "on", native == "on") for e in entries})
        if generator == "Ninja":
            link = subprocess.check_output([cache["CMAKE_MAKE_PROGRAM:FILEPATH"], "-C", build,
                                            "-t", "commands", name], text=True).splitlines()[-1]
        else:
            link = next(build.glob(f"**/CMakeFiles/{name}.dir/link.txt")).read_text()
        link_flags = check_flags(link, lto == "on", native == "on", link=True)
        yield dict(target=name, backend=backend, projection=dim or "full", lto=lto, native=native,
                   compiler=subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
                   compile_flags=" | ".join(compile_flags), link_flags=link_flags)


def prepare(converter, source, shape, dim, scan_file):
    """调用 C++ 转换工具并在相同输入上计算 Python 参考分数。"""
    pixels, lines, bands = shape
    detector = ERX(bands, pixels, 99, dim or None, 0.1, True, random_state=SEED)
    weights = (np.ascontiguousarray(detector.random_projector.components_.toarray())
               if dim else np.empty((0, bands)))
    expected = np.full((lines, pixels), -12345.0)
    scan = convert_replay(converter, source, scan_file, (lines, pixels, bands), dim, 99, 0.1, True, weights)
    with np.errstate(invalid="ignore"):
        for i, line in enumerate(scan):
            score = detector.forward(line)
            if score is not None:
                expected[i] = score
    return expected, sha256(scan).hexdigest(), sha256(weights).hexdigest()


def measure(build, converter, dataset, group, repeats, temp, cpu):
    """先逐像素校验，再轮换通过校验的目标测量吞吐量；失败配置保留实际误差。"""
    source = ROOT / "data" / DATA[dataset]
    pixels, lines, bands = np.load(source, mmap_mode="r").shape
    dim = group[0]["projection"]
    scan, output = temp / "scan.bin", temp / "scores.bin"
    expected, input_hash, weight_hash = prepare(converter, source, (pixels, lines, bands),
                                                0 if dim == "full" else dim, scan)
    scored = lines - 98
    rows = []
    for target in group:
        exe = build / "throughput" / target["target"]
        subprocess.run([exe, scan, output], stdout=subprocess.PIPE, check=True)
        actual = np.fromfile(output).reshape(lines, pixels)
        close = np.isclose(actual[98:], expected[98:], atol=ATOL, rtol=RTOL, equal_nan=True)
        diff = np.abs(actual[98:] - expected[98:])
        finite = diff[np.isfinite(diff)]
        ok = bool(close.all() and np.all(actual[:98] == -12345))
        rows.append(dict(dataset=dataset, **target, lines=lines, pixels=pixels, bands=bands,
                         scored_lines=scored, buffer_len=99, momentum=0.1, normalise=True, seed=SEED,
                         cpu=cpu, input_sha256=input_hash, weights_sha256=weight_hash, parity=ok,
                         mismatched_pixels=int(np.count_nonzero(~close)), atol=ATOL, rtol=RTOL,
                         max_abs_error=finite.max() if finite.size else "", runs_lines_s=[]))
    for repeat in range(repeats):
        offset = repeat % len(rows)
        for row in rows[offset:] + rows[:offset]:
            if row["parity"]:
                ns = int(subprocess.check_output([build / "throughput" / row["target"], scan, output]))
                row["runs_lines_s"].append(scored * 1e9 / ns)
    for row in rows:
        rates = row["runs_lines_s"]
        median = float(np.median(rates)) if rates else None
        row.update(runs_lines_s=json.dumps(rates), repeats=len(rates), median_lines_s=median,
                   median_spectra_s=median * pixels if rates else None, median_us_line=1e6 / median if rates else None)
    return rows


def live_replay(binary, converter, dim, dataset, temp):
    """直接回放 CLion 选中的可执行文件，让子进程的分段进度直通控制台。"""
    source = ROOT / "data" / DATA[dataset]
    pixels, lines, bands = np.load(source, mmap_mode="r").shape
    print(f"{binary.name} | {dataset}: {lines} lines × {pixels} pixels × {bands} bands", flush=True)
    print("正在准备共享投影和 Python 参考分数…", flush=True)
    scan, output = temp / "scan.bin", temp / "scores.bin"
    expected, _, _ = prepare(converter, source, (pixels, lines, bands), dim, scan)
    print("开始回放，前 98 行预热，每 256 条出分行刷新本段吞吐量。", flush=True)
    ns = int(subprocess.check_output([binary, scan, output, "--progress"]))
    actual = np.fromfile(output).reshape(lines, pixels)
    if not (np.all(actual[:98] == -12345) and
            np.allclose(actual[98:], expected[98:], atol=ATOL, rtol=RTOL, equal_nan=True)):
        raise ValueError("逐像素 Python 对照失败")
    rate = (lines - 98) * 1e9 / ns
    print(f"整段平均 {rate:,.1f} lines/s | {rate * pixels:,.1f} spectra/s | "
          f"{1e6 / rate:.2f} µs/line | Python 对照通过", flush=True)


def default_live_target():
    """优先复用吞吐量构建中的 5 维 Eigen 目标，其次查找 CLion profile。"""
    name = "erx_eigen_d5_lto_off_native_on"
    builds = [ROOT / "build" / "throughput-clang", *sorted(ROOT.glob("cmake-build-*"))]
    for build in builds:
        binary = build / "throughput" / name
        if binary.is_file() and os.access(binary, os.X_OK):
            return binary
    for build in builds:
        if (build / "CMakeCache.txt").is_file():
            subprocess.run(["cmake", "--build", build, "--target", name], check=True)
            return build / "throughput" / name
    raise FileNotFoundError("请先在 CLion 加载 CMake 项目，或按 README 配置吞吐量构建目录。")


# 每行只写配置、主指标和数值校验；保留各轮速率供检查波动。
SUMMARY_FIELDS = ("dataset", "backend", "projection", "lto", "native", "median_lines_s",
                  "parity", "max_abs_error", "runs_lines_s")


def run():
    """按数据集、投影维数顺序执行，逐组落盘到本次唯一的 CSV。"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", type=Path)
    mode.add_argument("--live", nargs=2, metavar=("BINARY", "DIM"))
    parser.add_argument("--datasets", nargs="+", choices=DATA)
    parser.add_argument("--target", help="只运行一个已构建的实验目标")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.build is None and args.live is None:
        if args.target or args.output:
            parser.error("--target 和 --output 用于批量实验，请指定 --build")
        args.live = (default_live_target(), 5)
        args.datasets = args.datasets or ["Beach"]
    args.datasets = args.datasets or list(DATA)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    os.sched_setaffinity(0, {args.cpu})
    if args.live:
        binary, dim = args.live
        binary = Path(binary).resolve()
        build = next(parent for parent in binary.parents if (parent / "CMakeCache.txt").is_file())
        converter = scan_converter(build)
        with TemporaryDirectory() as folder, threadpool_limits(limits=1):
            for dataset in args.datasets:
                live_replay(binary, converter, int(dim), dataset, Path(folder))
        return 0
    build = args.build.resolve()
    configs = list(target_matrix(build, args.target))
    if len(configs) != (1 if args.target else 64):
        parser.error("Unknown target or incomplete matrix")
    converter = scan_converter(build)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = args.output or ROOT / "results" / "erx" / f"throughput_{stamp}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with TemporaryDirectory() as folder, threadpool_limits(limits=1), dest.open("x") as stream:
        writer = None
        for dataset in args.datasets:
            for dimension in dict.fromkeys(t["projection"] for t in configs):
                group = [t for t in configs if t["projection"] == dimension]
                rows = measure(build, converter, dataset, group, args.repeats, Path(folder), args.cpu)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
                    writer.writeheader()
                writer.writerows(rows)
                stream.flush()
                failed = sum(not row["parity"] for row in rows)
                failures += failed
                print(f"{dataset} {dimension}: {len(rows) - failed}/{len(rows)} passed", file=sys.stderr, flush=True)
    print(dest)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(run())
