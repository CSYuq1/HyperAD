"""汇总融合 SIMD 的线程配比实验，检查分数、双槽时序并保留每组配对数据。"""
import argparse
from pathlib import Path

import numpy as np

from summarize_erx_hybrid import table, write_csv


def stats(ns):
    """从单行纳秒样本直接求最近秩百分位，统一换算到微秒。"""
    if ns.min() < 0:
        raise ValueError("Reversed timestamps")
    q = np.percentile(ns, [50, 95, 99, 99.9], method="inverted_cdf")
    return dict(mean=round(float(ns.mean()/1000), 3), p50=q[0]/1000, p95=q[1]/1000,
                p99=q[2]/1000, p999=q[3]/1000)


def phases(events, s, name, stages, workers):
    """两个组各取实际墙钟时长，各线程另计等待与计算，不能累加重叠区间。"""
    wait, active, prepared, merged, updated, factored, solve, solved, done, joined, finish = events[:, :, 3:].T
    last_p, last_s = done[s:].max(axis=0), done[:s].max(axis=0)
    if (np.any(last_p > joined[s]) or np.any(last_s > joined[0]) or np.any(active[0] < finish[s])
            or np.any(active[1:s] < factored[0]) or np.any(active[s+1:] < active[s])):
        raise ValueError(f"Early handoff in {name}")
    metrics = {
        "projection_group": finish[s]-active[s],
        "projection_max": (prepared[s:]-active[s:]).max(axis=0),
        "local_stats_max": (done[s:]-prepared[s:]).max(axis=0),
        "producer_wait_free": active[s]-wait[s],
        "producer_join": joined[s]-done[s],
        "producer_join_tail": joined[s]-last_p,
        "consumer_wait_ready": active[0]-wait[0],
        "scoring_group": finish[0]-active[0],
        "merge": merged[0]-active[0],
        "ema": updated[0]-merged[0],
        "cholesky": factored[0]-updated[0],
        "center_max": (prepared[:s]-solve[:s]).max(axis=0),
        "solve_max": (solved[:s]-prepared[:s]).max(axis=0),
        "norm_max": (done[:s]-solved[:s]).max(axis=0),
        "parallel_score": joined[0]-factored[0],
        "consumer_join": joined[0]-done[0],
        "consumer_join_tail": joined[0]-last_s,
        "normalization": finish[0]-joined[0],
    }
    for stage, data in metrics.items():
        stages.append(dict(team=name, stage=stage, **stats(data)))
    for i in range(len(wait)):
        measures = dict(wait=active[i]-wait[i], work=done[i]-active[i])
        if i in (0, s):
            measures.update(join=joined[i]-done[i])
        if i < s:
            measures.update(center=prepared[i]-solve[i], solve=solved[i]-prepared[i], norm=done[i]-solved[i])
        else:
            measures.update(projection=prepared[i]-active[i], local_stats=done[i]-prepared[i])
        for stage, data in measures.items():
            workers.append(dict(team=name, worker=f"S{i}" if i < s else f"P{i-s}", stage=stage, **stats(data)))


def main():
    """逐进程核对末轮输出，按相同轮次与原版融合 4+1 比较。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    reference = np.fromfile(root/"ref/single.bin", dtype="<f8")
    base = np.fromfile(root/"run-0/fused/scores.bin", dtype="<f8")
    if not reference.size or not np.isfinite(reference).all():
        raise ValueError("Invalid sequential reference")
    stages, workers, summary, paired = [], [], [], []
    names = ["fused", "4+1", "5+1", "4+2", "6+1", "5+2", "4+3", "7+1", "6+2", "5+3", "4+4"]
    for name in names:
        p, s = map(int, ("4+1" if name == "fused" else name).split("+"))
        rates, latency, traces, errors = [], [], [], []
        for i in range(len(names)):
            d = root/f"run-{i}"/name
            scores = np.fromfile(d/"scores.bin", dtype="<f8")
            for expected in (reference, base):
                np.testing.assert_allclose(scores, expected, rtol=1e-9, atol=1e-9, equal_nan=False)
            errors.append([np.max(np.abs(scores-x)) for x in (reference, base)])
            rate = np.loadtxt(d/"rate.csv", delimiter=",", skiprows=1, ndmin=2)[:, 2]
            t = table(d/"latency.csv").reshape(5, -1, 5)
            ev = table(d/"events.csv").reshape(2, -1, p+s, 14)
            if (len(rate) != 5 or t.shape[1] != ev.shape[1] or np.any(ev[..., 2] != np.arange(p+s))
                    or np.any(np.diff(t[:, :, 1], axis=1) != 1) or np.any(ev[..., 1] != t[0, :, 1, None])
                    or np.any(t[:, 2:, 3] < t[:, :-2, 4]) or np.any(np.diff(t[:, :, 4], axis=1) < 0)
                    or np.any(ev[:, 2:, s:, 4] < ev[:, :-2, 0, 13, None])):
                raise ValueError(f"Incomplete replay or early slot reuse in {d}")
            rates.append(rate)
            latency.append(t[:, :, 4]-t[:, :, 2])
            traces.append(ev.reshape(-1, p+s, 14))
            paired.append(dict(run=i, team=name, lines_s=np.median(rate), **stats(latency[-1])))
        phases(np.concatenate(traces), s, name, stages, workers)
        medians = np.median(rates, axis=1)
        if name == "fused":
            baseline = medians
        summary.append(dict(team=name, lines_s=round(float(np.median(rates)), 2),
                            paired_gain_pct=round(float(100*(np.median(medians/baseline)-1)), 3),
                            wins=int((medians > baseline).sum()), lines=np.size(latency),
                            **stats(np.array(latency)), max_abs_serial=max(x[0] for x in errors),
                            max_abs_fused=max(x[1] for x in errors)))
    for label, rows in (("summary", summary), ("stages", stages), ("workers", workers), ("paired", paired)):
        write_csv(root/f"{label}.csv", rows)


if __name__ == "__main__":
    main()
