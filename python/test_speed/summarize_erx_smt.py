"""核验 SMT 硬件映射、分数与流水线事件，计算相对原版 6+2 的同轮增益。"""
import argparse
from pathlib import Path

import numpy as np

from summarize_erx_fused import phases, stats
from summarize_erx_hybrid import table, write_csv


def main():
    """逐进程核对末轮输出，按相同轮次与原版融合 6+2 比较。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    reference = np.fromfile(root/"ref/single.bin", dtype="<f8")
    base = np.fromfile(root/"run-0/6+2-base/6+2/scores.bin", dtype="<f8")
    if not reference.size or not np.isfinite(reference).all():
        raise ValueError("Invalid sequential reference")
    stages, workers, summary, paired = [], [], [], []
    for line in (root/"layouts.txt").read_text().splitlines():
        name, *cpus = line.split()
        team = name.split("-")[0]
        p, s = map(int, team.split("+"))
        if len(set(cpus)) != p+s or len(cpus) != p+s:
            raise ValueError(f"Invalid CPU layout for {name}")
        rates, latency, traces, errors = [], [], [], []
        for i in range(7):
            d = root/f"run-{i}"/name/team
            if not name.endswith("-base"):
                observed = table(d/"placement.csv")
                expected = np.column_stack((np.arange(p+s), list(map(int, cpus)), np.ones(p+s)))
                np.testing.assert_array_equal(observed, expected)
            scores = np.fromfile(d/"scores.bin", dtype="<f8")
            for expected in (reference, base):
                np.testing.assert_allclose(scores, expected, rtol=1e-9, atol=1e-9, equal_nan=False)
            errors.append([np.max(np.abs(scores-x)) for x in (reference, base)])
            rate = np.loadtxt(d/"rate.csv", delimiter=",", skiprows=1, ndmin=2)[:, 2]
            t = table(d/"latency.csv").reshape(5, -1, 5)
            ev = table(d/"events.csv").reshape(2, -1, p+s, 14)
            if (len(rate) != 5 or not np.all(rate > 0) or t.shape[1] != ev.shape[1] or np.any(ev[..., 2] != np.arange(p+s))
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
        if name == "6+2-base":
            baseline = medians
        summary.append(dict(team=name, lines_s=round(float(np.median(rates)), 2),
                            paired_gain_pct=round(float(100*(np.median(medians/baseline)-1)), 3),
                            wins=int((medians > baseline).sum()), lines=np.size(latency),
                            above_1ms=int(np.sum(np.array(latency) > 1_000_000)),
                            **stats(np.array(latency)), max_abs_serial=max(x[0] for x in errors),
                            max_abs_fused=max(x[1] for x in errors)))
    for label, rows in (("summary", summary), ("stages", stages), ("workers", workers), ("paired", paired)):
        write_csv(root/f"{label}.csv", rows)


if __name__ == "__main__":
    main()
