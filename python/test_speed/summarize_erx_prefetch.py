"""独立筛选 A–E 距离，复用融合流水线阶段定义并单列预取与令牌等待。"""
import argparse
from pathlib import Path

import numpy as np

from summarize_erx_fused import phases, stats
from summarize_erx_hybrid import table, write_csv


def rate(path):
    """读取无探针的五次速率。"""
    x = np.loadtxt(path/"rate.csv", delimiter=",", skiprows=1, ndmin=2)
    if x.shape != (5, 3) or not np.all(x[:, 2] > 0):
        raise ValueError(path)
    return x[:, 2]


def select(root):
    """仅用正反两次筛选的速率中位数，后续独立复测。"""
    for team in ("6+2", "7+1"):
        d = root/team
        names = sorted(p.name for p in (d/"screen-0").iterdir() if p.is_dir())
        rates = {name: np.median([rate(d/f"screen-{i}"/name) for i in range(2)]) for name in names}
        winners = [max((k for k in names if k.startswith(strategy)), key=rates.get) for strategy in "ABCDE"]
        (d/"selection.txt").write_text(" ".join(["original", "off", *winners])+"\n")
        print(team, winners, flush=True)


def measure(paths, team, name, reference, original, stages, workers, pairs):
    """检查原始时间戳和每个进程保存的完整分数，区分发出提示与令牌等待。"""
    s = int(team[-1])
    rates, delays, traces, errors = [], [], [], []
    for i, path in enumerate(paths):
        scores = np.fromfile(path/"scores.bin", dtype="<f8")
        for expected in (reference, original):
            np.testing.assert_allclose(scores, expected, atol=1e-9, rtol=1e-9, equal_nan=False)
        errors.append([np.max(np.abs(scores-x)) for x in (reference, original)])
        r = rate(path)
        t = table(path/"latency.csv").reshape(5, -1, 5)
        ev = table(path/"events.csv").reshape(2, -1, 8, 14 if name == "original" else 17)
        if (t.shape[1] != ev.shape[1] or np.any(ev[..., 2] != np.arange(8))
                or np.any(np.diff(t[:, :, 1], axis=1) != 1) or np.any(ev[..., 1] != t[0, :, 1, None])
                or np.any(t[:, 2:, 3] < t[:, :-2, 4]) or np.any(np.diff(t[:, :, 4], axis=1) < 0)
                or np.any(ev[:, 2:, s:, 4] < ev[:, :-2, 0, 13, None])):
            raise ValueError(f"Incomplete replay or early slot reuse in {path}")
        rates.append(r)
        elapsed = t[:, :, 4]-t[:, :, 2]
        delays.append(elapsed)
        traces.append(ev.reshape(-1, 8, ev.shape[-1]))
        pairs.append(dict(team=team, case=name, run=i, lines_s=np.median(r), **stats(elapsed)))
    data = np.concatenate(traces)
    a, w = [], []
    phases(data[:, :, :14], s, team, a, w)
    if name[0] in "ABDE":
        queued, begin, end = data[:, :, 14:].T
        for j in ([0] if name.startswith("E") else range(s, 8)):
            active = begin[j] > 0
            who = "S0" if j == 0 else f"P{j-s}"
            w.append(dict(team=team, worker=who, stage="hint", **stats((end[j]-begin[j])[active])))
            if name.startswith("D"):
                w.append(dict(team=team, worker=who, stage="wave_wait", **stats(begin[j]-queued[j])))
        a.append(dict(team=team, stage="hint_max", **stats((end-begin).max(axis=0))))
        if name.startswith("D"):
            a.append(dict(team=team, stage="wave_wait_max", **stats((begin-queued).max(axis=0))))
    stages.extend(dict(case=name, **x) for x in a)
    workers.extend(dict(case=name, **x) for x in w)
    latency = np.array(delays)
    return dict(team=team, case=name, lines_s=round(float(np.median(rates)), 2),
                samples=latency.size, **stats(latency), above_1ms=int((latency>1000000).sum()),
                max_abs_serial=max(e[0] for e in errors), max_abs_original=max(e[1] for e in errors))


def summarize(root):
    """选距和正式结果分别输出，吞吐配对只用同一阶段、同一线程配置的进程。"""
    reference = np.fromfile(root/"ref/single.bin", dtype="<f8")
    for prefix, rounds in (("screen", 2), ("run", 7)):
        summary, stages, workers, pairs = [], [], [], []
        for team in ("6+2", "7+1"):
            d = root/team
            original = np.fromfile(d/"run-0/original/scores.bin", dtype="<f8")
            names = sorted(p.name for p in (d/f"{prefix}-0").iterdir() if p.is_dir())
            for name in names:
                paths = [d/f"{prefix}-{i}"/name for i in range(rounds)]
                row = measure(paths, team, name, reference, original, stages, workers, pairs)
                for base in (["off"] if prefix == "screen" else ["original", "off"]):
                    ratios = [np.median(rate(p))/np.median(rate(p.parent/base)) for p in paths]
                    row[f"gain_pct_vs_{base}"] = round(float(100*(np.median(ratios)-1)), 3)
                    row[f"wins_vs_{base}"] = sum(bool(x>1) for x in ratios)
                summary.append(row)
        for label, rows in (("summary", summary), ("stages", stages), ("workers", workers), ("paired", pairs)):
            write_csv(root/f"{prefix}-{label}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    if args.select:
        select(args.directory)
    else:
        summarize(args.directory)
