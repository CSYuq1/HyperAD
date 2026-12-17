"""汇合实验的逐像素验证、延迟分位数、阶段与线程等待汇总。"""
from pathlib import Path
import sys

import numpy as np

from summarize_erx_ema import moments, reference, write


def read(path):
    return np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64)


def events(folder, count):
    path = folder / "events.csv"
    with path.open() as file:
        keys = file.readline().strip().split(",")
    data = read(path).reshape(2, 2974, count, -1)
    e = dict(zip(keys, np.moveaxis(data, -1, 0)))
    if folder.name != "B16":
        return e

    # 原始 erx_ema 记录绝对时钟，转换到实验使用的累计线程纳秒。
    def delta(start, end):
        return np.where((e[start] > 0) & (e[end] > 0), e[end]-e[start], 0)

    local = delta("projected", "local")
    local[:, np.arange(2974) % 16 != 0] = 0
    zero = np.zeros_like(local)
    return dict(submit=e["wait"], finish=e["finish"], project=delta("active", "projected"),
                local=local, merge=delta("merge", "stats"), ema=delta("stats", "updated"),
                llt=delta("updated", "factored"), center=delta("solve", "prepared"),
                solve=delta("prepared", "solved"), norm=delta("solved", "done"),
                normalize=delta("normalize", "finish"), start_wait=delta("wait", "active"),
                join_wait=delta("done", "joined"), model_wait=zero, dispatch=zero, parks=zero,
                blocks=(e["projected"] > 0).astype(int))


def main(out, scan):
    ref = reference(moments(scan), 16, True)
    summary, threads, stages, repeats = [], [], [], []
    for name in ("B16", "A", "B", "C", "D", "E", "spin"):
        count = 9 if name in ("E", "spin") else 8
        rates, latency, timings = [], [], []
        error = 0.
        for r in range(7):
            d = out / f"run-{r}" / name
            scores = np.fromfile(d / "scores.bin", "<f8").reshape(3072, 452)
            if not np.all(scores[:98] == -12345):
                raise ValueError("Early scores")
            y = scores[98:].ravel()
            np.testing.assert_allclose(y, ref, atol=1e-9, rtol=1e-9, equal_nan=False)
            error = max(error, abs(y-ref).max())
            speed = np.loadtxt(d / "rate.csv", delimiter=",", skiprows=1)[:, 2]
            t = read(d / "latency.csv")
            us = (t[:, 4]-t[:, 2])/1000
            if len(us) != 14870 or len(speed) != 5 or min(us) <= 0:
                raise ValueError("Bad timing")
            rates.extend(speed)
            latency.extend(us)
            repeats.append(dict(name=name, run=r, lines_s=np.median(speed),
                                p99_us=np.percentile(us, 99, method="inverted_cdf"), p999_us=np.percentile(us, 99.9, method="inverted_cdf")))
            timings.append(events(d, count))
        e = {k: np.concatenate([t[k] for t in timings]) for k in timings[0]}
        span = (e["finish"].max((1, 2)) - e["submit"][:, 0].min(1)).sum()
        waits = ("start_wait", "join_wait", "model_wait")
        wait = sum(e[k] for k in waits)
        scale = 1000 * wait.shape[0] * wait.shape[1]
        for j in range(count):
            role = ("S"+str(j) if j < 2 else "P"+str(j-2)) if j < 8 else "update"
            threads.append(dict(name=name, role=role, wait_pct=100*wait[:, :, j].sum()/span,
                                **{k+"_us": e[k][:, :, j].sum()/scale for k in waits},
                                blocks=e["blocks"][:, :, j].sum(), parks=e["parks"][:, :, j].sum()))
        keys = "project local merge ema llt center solve norm normalize dispatch".split()
        stages.append(dict(name=name, **{k: e[k].sum()/scale for k in [*keys, *waits]}))
        row = dict(name=name, lines_s=np.median(rates), mean_us=np.mean(latency),
                   **dict(zip(("p50_us", "p99_us", "p999_us"), np.percentile(
                       latency, [50, 99, 99.9], method="inverted_cdf"))),
                   wait_us=wait.sum()/scale, wait_pct=100*wait.sum()/span/count,
                   main8_wait_pct=100*wait[:, :, :8].sum()/span/8, max_error=error)
        summary.append(row)
        print(name, round(row["lines_s"]), round(row["p999_us"], 2), error, flush=True)
    for label, rows in (("summary", summary), ("threads", threads), ("stages", stages), ("runs", repeats)):
        write(out / (label+".csv"), rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
