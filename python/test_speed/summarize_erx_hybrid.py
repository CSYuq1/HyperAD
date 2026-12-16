"""汇总 erx_hybrid 输出。只在回放结束后读取 C++ 原始时间戳与双精度分数。"""
import argparse
import csv
from pathlib import Path

import numpy as np


def table(path):
    """列名保留事件含义，使用整型纳秒避免大时钟值相减损失精度。"""
    return np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)


def write_csv(path, records):
    """按第一条记录的字段顺序输出。"""
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def stats(samples):
    """时间样本为纳秒，返回微秒均值与最近秩百分位。"""
    if samples.min() < 0:
        raise ValueError("Reversed timestamps")
    q = np.percentile(samples, [50, 95, 99], method="inverted_cdf")
    return {key: round(float(x) / 1000, 3)
            for key, x in zip(("mean", "p50", "p95", "p99"), (samples.mean(), *q))}


def analyze(name, paths, reference, stages, workers):
    """按独立进程聚合吞吐和延迟，另从诊断回放计算各线程的活动与等待。"""
    mode, split = name.split("_")
    p, s = map(int, split.split("+"))
    rates, timings, traces = [], [], []
    exact, max_error = True, 0.
    for path in paths:
        rate = np.loadtxt(path / "rate.csv", delimiter=",", skiprows=1, ndmin=2)
        latency = table(path / "latency.csv")
        events = table(path / "events.csv").reshape(-1, p+s, 14)
        scores = np.fromfile(path / "scores.bin", dtype="<f8")
        if scores.shape != reference.shape or not np.isfinite(scores).all():
            raise ValueError(f"Invalid scores in {path}")
        np.testing.assert_allclose(scores, reference, rtol=1e-9, atol=1e-9)
        exact &= scores.tobytes() == reference.tobytes()
        max_error = max(max_error, float(np.max(np.abs(reference-scores))))
        if len(rate) != 5 or len(latency)*2 != len(events)*5:
            raise ValueError(f"Incomplete runs in {path}")
        if not (events[:, :, 2] == np.arange(p+s)).all():
            raise ValueError(f"Missing workers in {path}")
        for batch in (latency.reshape(5, -1, 5), events.reshape(2, -1, p+s, 14)[:, :, 0]):
            if not (np.diff(batch[:, :, 1], axis=1) == 1).all():
                raise ValueError("Missing scan lines")
        for batch in latency.reshape(5, -1, 5):
            if np.any(batch[2:, 3] < batch[:-2, 4]) or np.any(np.diff(batch[:, 4]) < 0):
                raise ValueError("Early slot reuse or out-of-order output")
        rates.extend(rate[:, 2])
        timings.append(latency)
        traces.append(events)

    t = np.concatenate(timings)
    events = np.concatenate(traces)
    wait, active, proj, summary, update, factor, solve, solved, done, join, finish = events[:, :, 3:].T
    common = dict(mode=mode, team=split)
    phases = {
        "producer_wait_free": active[s]-wait[s],
        "projection_group": finish[s]-active[s],
        "projection_slowest_worker": (proj[s:]-active[s:]).max(axis=0),
        "producer_join": join[s]-done[s],
        "consumer_wait_ready": active[0]-wait[0],
        "scoring_group": finish[0]-active[0],
        "statistics_or_merge": summary[0]-active[0],
        "ema": update[0]-summary[0],
        "cholesky": factor[0]-update[0],
        "solve_norm_group": join[0]-factor[0],
        "consumer_join": join[0]-done[0],
        "normalization": finish[0]-join[0],
    }
    if mode == "local":
        phases["local_stats_slowest_worker"] = (done[s:]-proj[s:]).max(axis=0)
    for key, sample in phases.items():
        stages.append(dict(**common, stage=key, **stats(sample)))
    for i in range(p+s):
        role = f"S{i}" if i < s else f"P{i-s}"
        samples = {"wait": active[i]-wait[i], "active_until_done": done[i]-active[i]}
        if i in (0, s):
            samples["join"] = join[i]-done[i]
        if i < s:
            samples.update(center_solve=solved[i]-solve[i], norm=done[i]-solved[i])
        else:
            samples["projection"] = proj[i]-active[i]
            if mode == "local":
                samples["local_stats"] = done[i]-proj[i]
        for key, sample in samples.items():
            workers.append(dict(**common, worker=role, stage=key, **stats(sample)))
    return dict(**common, rounds=len(rates), lines_s=round(float(np.median(rates)), 2),
                latency_samples=len(t), **stats(t[:, 4]-t[:, 2]),
                start_to_score_p50=stats(t[:, 4]-t[:, 3])["p50"],
                exact=exact, max_abs=max_error)


def main():
    """接受单次 CLion 输出或多次独立回放。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    root = args.directory
    runs = [root/"forward", root/"reverse"] if (root/"forward").exists() else [root]
    if (root/"rotated").exists():
        runs.append(root/"rotated")
    reference = np.fromfile(args.reference or root/"ref"/"single.bin", dtype="<f8")
    stages, workers, overall = [], [], []
    for path in sorted(runs[0].glob("*_*+*/rate.csv")):
        name = path.parent.name
        overall.append(analyze(name, [r/name for r in runs], reference, stages, workers))
    if not overall:
        parser.error("No hybrid measurements")
    for filename, rows in (("summary", overall), ("stages", stages), ("workers", workers)):
        write_csv(root/f"{filename}.csv", rows)


if __name__ == "__main__":
    main()
