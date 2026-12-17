"""Beach D20 全量逐像素参考、检测指标、分线程等待与阶段汇总。"""
import csv
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def moments(scan):
    with scan.open("rb") as f:
        header = list(map(float, f.readline().split()))
        if header != [3072, 452, 108, 20, 99, 0.1, 1]:
            raise ValueError("Expected Beach D20 with 98 history rows")
        w = np.fromfile(f, "<f8", 2160).reshape(20, 108)
        x = np.memmap(f, "<f8", "r", f.tell(), (3072, 452, 108))
        z = x @ w.T
    mu = z.mean(1)
    d = z - mu[:, None, :]
    return z, mu, d.transpose(0, 2, 1) @ d / 451 + 1e-5 * np.eye(20)


def reference(data, k, lag):
    z, mu, cov = data
    mean, bg = mu[0].copy(), cov[0].copy()
    y = []
    for i in range(1, len(z)):
        refresh = i < 98 or (i - 98) % k == 0
        if refresh and (not lag or i < 98):
            mean += 0.1 * (mu[i] - mean)
            bg += 0.1 * (cov[i] - bg)
        if i < 98:
            continue
        factor = np.linalg.cholesky(bg + 1e-5 * np.eye(20))
        r = np.linalg.norm(np.linalg.solve(factor, (z[i] - mean).T), axis=0)
        y.append((r - r.mean()) / r.std())
        if refresh and lag:
            mean += 0.1 * (mu[i] - mean)
            bg += 0.1 * (cov[i] - bg)
    return np.concatenate(y)


def read(path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=np.int64)


def stages(folder, threads):
    name = folder.name
    base = name == "6+2"
    split = base or name[0] in "AB"
    count = 9 if name.startswith("E") else 8
    t = read(folder / "events.csv").reshape(2, 2974, count)
    # 旧基线中 prepared 在投影组表示投影完成，在评分组表示中心化完成。
    def span(a, b):
        return np.where((a > 0) & (b > 0), b - a, 0)

    def diff(a, b):
        return span(t[a], t[b])

    if base:
        project = np.where(t["solve"] == 0, diff("active", "prepared"), 0)
        local = np.where(t["solve"] == 0, diff("prepared", "done"), 0)
    else:
        project, local = diff("active", "projected"), diff("projected", "local")
        local[:, np.arange(2974) % int(name[1:]) != 0] = 0
    norm = diff("joined" if base else "normalize", "finish")
    norm[:, :, 1:] = 0
    elapsed = t["finish"].max(axis=(1, 2)) - t["wait"][:, 0].min(axis=1)
    idle = diff("wait", "active")
    join = diff("done", "joined")
    for j in range(count):
        role = (("S" + str(j) if j < 2 else "P" + str(j - 2)) if split
                else "update" if name[0] in "DE" and j == count - 1 else "W" + str(j))
        a, b = idle[:, :, j].sum(), join[:, :, j].sum()
        threads.append(dict(name=name, role=role, start_wait_us=a / (1000 * len(t) * t.shape[1]),
                            join_wait_us=b / (1000 * len(t) * t.shape[1]), wait_pct=100 * (a + b) / elapsed.sum()))
    # 每有效行各线程累计的工作量，均摊未更新行。另给出每次实际执行的平均时间。
    work = dict(project=project, local=local, merge=diff("active" if base else "merge", "stats"),
                ema=diff("stats", "updated"), llt=diff("updated", "factored"),
                center=diff("solve", "prepared"), solve=diff("prepared", "solved"),
                norm=diff("solved", "done"), normalize=norm, start_wait=idle, join_wait=join)
    result = dict(wait_pct=100 * (idle + join).sum() / (count * elapsed.sum()))
    for label, values in work.items():
        result[label + "_thread_us_per_line"] = values.sum() / (1000 * len(t) * t.shape[1])
        result[label + "_us_per_call"] = values.sum() / (1000 * max(1, np.count_nonzero(values)))
    return result


def main(out, scan):
    data = moments(scan)
    mask = np.load("data/beach_dataset/beach_mask.npy").T[98:].ravel().astype(bool)
    summary, threads = [], []
    for k in (1, 2, 4, 8, 16, 32, 64, 128):
        for lag in (False, True):
            ref = reference(data, k, lag)
            names = [p + str(k) for p in ("BCDE" if lag else "A")]
            if k == 1 and not lag:
                names.insert(0, "6+2")
            for name in names:
                d = out / name
                scores = np.fromfile(d / "scores.bin", "<f8").reshape(3072, 452)
                if not np.all(scores[:98] == -12345):
                    raise ValueError("Early score")
                y = scores[98:].ravel()
                np.testing.assert_allclose(y, ref, atol=1e-9, rtol=1e-9, equal_nan=False)
                rates = np.loadtxt(d / "rate.csv", delimiter=",", skiprows=1)[:, 2]
                latency = read(d / "latency.csv")
                us = (latency["finish_ns"] - latency["submit_ns"]) / 1000
                if len(us) != 14870 or len(rates) != 5 or us.min() <= 0:
                    raise ValueError("Incomplete timing data")
                row = dict(name=name, k=k, lines_s=np.median(rates), min_lines_s=min(rates),
                           max_lines_s=max(rates), mean_us=us.mean(),
                           **dict(zip(("p50_us", "p99_us", "p999_us"), np.percentile(
                               us, [50, 99, 99.9], method="inverted_cdf"))),
                           auc=roc_auc_score(mask, y), ap=average_precision_score(mask, y),
                           recall_1pct=np.mean(y[mask] > np.quantile(y[~mask], .99)),
                           max_error=np.max(np.abs(y-ref)), **stages(d, threads))
                summary.append(row)
                print(name, round(row["lines_s"]), round(row["auc"], 5), flush=True)
    write(out / "summary.csv", summary)
    write(out / "threads.csv", threads)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
