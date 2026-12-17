"""按同一 ELF 的符号区间筛 AMD IBS 样本，按样本而非按进程平均计算权重分位数。"""
import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np

from summarize_erx_hybrid import write_csv


def ranges(path):
    """从 nm 清单匹配中心化与逐像素核，避免写死链接地址。"""
    result = {}
    for line in path.read_text().splitlines():
        for key, term in (("pixel", "AotPixelD20::pixel("), ("center", "::center_transpose(")):
            if term in line and "[clone" not in line:
                start, size = (int(x, 16) for x in line.split()[:2])
                result[key] = start, start+size
    if len(result) != 2:
        raise ValueError(f"Missing kernels in {path}")
    return result


def counters(path):
    """perf stat 窗口含 12 次预热及有效行回放，排除输入输出和首次加载。"""
    values = {}
    with path.open() as f:
        for row in csv.reader(f):
            if len(row) >= 5:
                if float(row[4]) < 99:
                    raise ValueError(f"Multiplexed event in {path}")
                values[row[2].split(":")[0]] = float(row[0])
    access = values["l2_cache_req_stat.dc_access_in_l2"]
    misses = access-values["l2_cache_req_stat.dc_hit_in_l2"]
    return [misses, 100*misses/access, values["ls_dmnd_fills_from_sys.dram_io_near"],
            values["l2_pf_miss_l2_l3.all"]]


def collect(path, symbols, observations):
    """只统计内核中被采到的加载。HitM 和 RAM 为两种独立分类。"""
    cmd = ["perf", "script", "-i", str(path), "-F", "cpu,ip,weight,data_src,addr"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            if "|OP LOAD|" not in line:
                continue
            fields = line.split()
            ip = int(fields[-1], 16)
            for key, (start, stop) in symbols.items():
                if start <= ip < stop:
                    sample = observations[key]
                    sample["loads"] += 1
                    for label, tag in (("ram", "LVL RAM"), ("hitm", "SNP HitM")):
                        if tag in line:
                            sample[label].append(int(fields[-2]))
    if proc.returncode:
        raise RuntimeError(f"perf script failed on {path}")


def main():
    """合并三次独立采样。原程序没有测量窗口开关，只纳入 IBS 对比。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    perf = root/"perf"
    rows, loads = [], []
    for team in ("6+2", "7+1"):
        for name in (root/team/"selection.txt").read_text().split():
            exe = "erx_fused" if name == "original" else "erx_prefetch"
            symbols = ranges(perf/f"{exe}.symbols")
            obs = {key: dict(loads=0, ram=[], hitm=[]) for key in symbols}
            stats = []
            for i in range(3):
                path = perf/team/name/str(i)
                if name != "original":
                    stats.append(counters(path/"stat.csv"))
                collect(path/"ibs.data", symbols, obs)
            if stats:
                count = np.fromfile(root/"ref/single.bin", dtype="<f8").size
                with (root/"scan-header.txt").open() as header:
                    lines, pixels = map(int, header.readline().split()[:2])
                if lines*pixels != count:
                    raise ValueError("Inconsistent input dimensions")
                n = 12*lines
                misses, pct, dram, pf = np.median(stats, axis=0)
                rows.append(dict(team=team, case=name, l2_misses_line=round(misses/n, 2),
                                 l2_miss_pct=round(pct, 3), dram_demand_line=round(dram/n, 2),
                                 l2_prefetch_l3_miss_line=round(pf/n, 2)))
            for key, sample in obs.items():
                row = dict(team=team, case=name, kernel=key, loads=sample["loads"])
                if not row["loads"]:
                    raise ValueError(f"No {key} samples")
                for label in ("ram", "hitm"):
                    x = sample[label]
                    row[label] = len(x)
                    row[label+"_pct"] = round(100*len(x)/row["loads"], 3)
                    for q in (50, 90):
                        row[f"{label}_p{q}"] = np.percentile(x, q, method="inverted_cdf") if x else ""
                loads.append(row)
    write_csv(perf/"cache.csv", rows)
    write_csv(perf/"loads.csv", loads)


if __name__ == "__main__":
    main()
