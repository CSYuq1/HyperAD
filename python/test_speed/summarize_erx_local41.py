"""复用混合流水线的回放校验和统计，补充分拆求解、分块负载和配对速率。"""
import argparse
from pathlib import Path

import numpy as np

from summarize_erx_hybrid import analyze, stats, table, write_csv


def breakdown(paths, variant):
    """逐批验证双缓冲的读写顺序。各阶段时间先按行相减，再跨进程聚合。"""
    events = np.concatenate([table(path/"events.csv").reshape(2, -1, 5, 14) for path in paths])
    if np.any(events[:, 2:, 1:, 4] < events[:, :-2, 0, 13, None]):
        raise ValueError("Producer reused a live slot")
    frames = events.reshape(-1, 5, 14)
    s, p = frames[:, 0], frames[:, 1:]
    leader = p[:, 0]
    last = p[:, :, 11].max(axis=1)
    if np.any(s[:, 4] < leader[:, 13]) or np.any(leader[:, 12] < last):
        raise ValueError("Incomplete projected row")
    samples = {
        "completion_spread": np.ptp(p[:, :, 11], axis=1),
        "work_spread": np.ptp(p[:, :, 11]-p[:, :, 4], axis=1),
        "leader_wait_for_work": last-leader[:, 11],
        "join_tail": leader[:, 12]-last,
        "handoff": s[:, 4]-np.maximum(s[:, 3], last),
        "center_solve": s[:, 10]-s[:, 9],
        "norm": s[:, 11]-s[:, 10],
    }
    # 原 erx_hybrid 未单独标记中心化结束，不能从求解总耗时猜测。
    if variant != "local_4+1":
        samples["center"] = s[:, 5]-s[:, 9]
        samples["solve"] = s[:, 10]-s[:, 5]
    return samples


def main():
    """每个进程先求吞吐中位数，同组再比较原版及专用等分对照。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    runs = [root/f"run-{i}" for i in range(12)]
    reference = np.fromfile(root/"ref/single.bin", dtype="<f8")
    if not reference.size or not np.isfinite(reference).all():
        raise ValueError("Invalid sequential reference")
    base = np.fromfile(runs[0]/"local_4+1/scores.bin", dtype="<f8")
    summaries, stages, workers, rates = [], [], [], {}
    latency = [dict(run=i) for i in range(len(runs))]
    for name in ("local_4+1", "control", "fused", "balanced"):
        paths = [d/name for d in runs]
        phases, threads = [], []
        summary = analyze("local_4+1", paths, reference, phases, threads)
        for row in [summary, *phases, *threads]:
            row["mode"] = name
        stages.extend(phases)
        workers.extend(threads)
        for stage, data in breakdown(paths, name).items():
            stages.append(dict(mode=name, team="4+1", stage=stage, **stats(data)))
        errors, medians = [], []
        for record, path in zip(latency, paths):
            t = table(path/"latency.csv")
            times = stats(t[:, 4]-t[:, 2])
            for key in ("p50", "p99"):
                record[f"{name}_{key}"] = times[key]
            scores = np.fromfile(path/"scores.bin", dtype="<f8")
            np.testing.assert_allclose(scores, base, rtol=1e-9, atol=1e-9)
            errors.append(np.max(np.abs(scores-base)))
            medians.append(np.median(np.loadtxt(path/"rate.csv", delimiter=",", skiprows=1)[:, 2]))
        summary["max_abs_vs_local"] = max(errors)
        rates[name] = np.array(medians)
        summaries.append(summary)
    for row in summaries:
        for baseline in ("local_4+1", "control"):
            ratio = rates[row["mode"]]/rates[baseline]
            row[f"gain_pct_vs_{baseline}"] = round(100*(np.median(ratio)-1), 3)
            row[f"wins_vs_{baseline}"] = int((ratio > 1).sum())
    paired = [dict(run=i, **{k: v[i] for k, v in rates.items()}) for i in range(len(runs))]
    for table_name, rows in (("summary", summaries), ("stages", stages), ("workers", workers),
                             ("paired", paired), ("paired-latency", latency)):
        write_csv(root/f"{table_name}.csv", rows)


if __name__ == "__main__":
    main()
