"""Beach 全幅 B16 校准对照。独立稠密参考、低虚警检出、事件统计和可视化。"""
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_curve

from diagnose_beach_edge import metrics
from summarize_erx_ema import moments, write


def reference(scan):
    """从第二行开始计算旧模型距离，历史区逐行更新，有效区每 16 行更新。"""
    z, mu, cov = moments(scan)
    mean, bg = mu[0].copy(), cov[0].copy()
    raw = []
    for i in range(1, len(z)):
        factor = np.linalg.cholesky(bg + 1e-5*np.eye(20))
        raw.append(np.linalg.norm(np.linalg.solve(factor, (z[i]-mean).T), axis=0))
        if i < 98 or (i-98) % 16 == 0:
            mean += .1*(mu[i]-mean)
            bg += .1*(cov[i]-bg)
    x = np.array(raw)
    y = x[97:]
    row_mean = y.mean(1, keepdims=True)
    med = np.median(y, axis=1, keepdims=True)
    central = np.sort(y, axis=1)[:, 22:-22]
    result = dict(A=(y-row_mean)/y.std(1, keepdims=True), B=y,
                  C=(y-med)/(1.4826*np.median(abs(y-med), axis=1, keepdims=True)),
                  D=(y-central.mean(1, keepdims=True))/central.std(1, keepdims=True))
    # 与 C++ 的方差递推、环形窗口和在线均值独立，分别用二阶矩、切片和直接均值。
    first = x[0].mean()
    second = np.mean(x[0]**2)
    for line in x[1:97]:
        first = .9*first+.1*line.mean()
        second = .9*second+.1*np.mean(line**2)
    q50 = np.median(x, axis=1)
    q95 = np.quantile(x, .95, axis=1, method="inverted_cdf")
    bias = x[:97].mean(0)-x[:97].mean()
    e, f, g = [], [], []
    for i, line in enumerate(y, 97):
        e.append((line-first)/np.sqrt(second-first**2))
        lo, hi = q50[i-64:i].mean(), q95[i-64:i].mean()
        f.append((line-lo)/(hi-lo))
        g.append(line-bias)
        first = .9*first+.1*line.mean()
        second = .9*second+.1*np.mean(line**2)
        bias = (127*bias+line-line.mean())/128
    result.update(E=np.array(e), F=np.array(f), G=np.array(g))
    return result


def read(path):
    return np.loadtxt(path, skiprows=1, delimiter=",", dtype=np.int64)


def stages(folders, name, threads):
    t = np.stack([read(d/"events.csv") for d in folders]).reshape(-1, 2974, 8, 18)

    with (folders[0]/"events.csv").open() as keys:
        stamps = dict(zip(keys.readline().strip().split(","), np.moveaxis(t, -1, 0)))

    def delta(start, end):
        a, b = stamps[start], stamps[end]
        return np.where((a > 0) & (b > 0), b-a, 0)

    local = delta("projected", "local")
    local[:, np.arange(2974) % 16 != 0] = 0
    idle, join = delta("wait", "active"), delta("done", "joined")
    elapsed = (stamps["finish"].max((1, 2))-stamps["wait"][:, 0].min(1)).sum()
    scale = len(t)*2974*1000
    for j in range(8):
        a, b = idle[:, :, j].sum(), join[:, :, j].sum()
        threads.append(dict(name=name, thread=f"S{j}" if j < 2 else f"P{j-2}",
                            start_us=a/scale, join_us=b/scale, wait_pct=100*(a+b)/elapsed))
    work = dict(project=delta("active", "projected"), local=local, merge=delta("merge", "stats"),
                ema=delta("stats", "updated"), llt=delta("updated", "factored"),
                center=delta("solve", "prepared"), solve=delta("prepared", "solved"),
                norm=delta("solved", "done"), calibration=delta("normalize", "finish"),
                start_wait=idle, join_wait=join)
    return dict(name=name, **{k: v.sum()/scale for k, v in work.items()},
                wait_pct=100*(idle+join).sum()/elapsed/8)


def scores(folder):
    x = np.fromfile(folder/"scores.bin", "<f8").reshape(3072, 452)
    np.testing.assert_array_equal(x[:98], -12345.)
    return x[98:]


def main(out, scan):
    mask = np.load("data/beach_dataset/beach_mask.npy").T[98:].astype(bool)
    refs = reference(scan)
    summary, timings, threads, accuracy, repeats = [], [], [], [], []
    curves = {}
    for name, ref in refs.items():
        folders = [out/f"run-{r}"/name for r in range(7)]
        speed, delay, errors = [], [], []
        for r, d in enumerate(folders):
            y = scores(d)
            np.testing.assert_allclose(y, ref, atol=1e-9, rtol=1e-9, equal_nan=False)
            errors.append(np.max(abs(y-ref)))
            rates = np.loadtxt(d/"rate.csv", skiprows=1, delimiter=",")[:, 2]
            t = read(d/"latency.csv")
            us = (t[:, 4]-t[:, 2])/1000
            if len(rates) != 5 or len(us) != 14870 or us.min() <= 0:
                raise ValueError(f"Incomplete timing in {d}")
            speed.extend(rates)
            delay.extend(us)
            repeats.append(dict(name=name, run=r, lines_s=np.median(rates),
                                p999_us=np.percentile(us, 99.9, method="inverted_cdf")))
        if name == "A":
            np.testing.assert_allclose(scores(out/"control"/"A"), y, atol=1e-9, rtol=1e-9)
        y = scores(folders[0])
        acc = metrics(name, y, mask)
        alarms = y > acc["threshold_0.001"]
        acc["fp_positions_0.001"] = int(((alarms & ~mask).any(axis=0)).sum())
        acc["lines_with_tp_0.001"] = int(((alarms & mask).any(axis=1)).sum())
        accuracy.append(acc)
        fpr, tpr, _ = roc_curve(mask.ravel(), y.ravel())
        curves[name] = (fpr, tpr)
        stage = stages(folders, name, threads)
        timings.append(stage)
        row = dict(name=name, lines_s=np.median(speed), mean_us=np.mean(delay),
                   **dict(zip(("p50_us", "p99_us", "p999_us"), np.percentile(
                       delay, [50, 99, 99.9], method="inverted_cdf"))),
                   over_1ms=int((np.array(delay) >= 1000).sum()), calibration_us=stage["calibration"],
                   wait_pct=stage["wait_pct"], max_error=max(errors),
                   **{k: v for k, v in acc.items() if k.startswith(("recall_", "auc", "ap", "edge_fp_"))})
        summary.append(row)
        print(name, round(row["lines_s"]), round(row["ap"], 5), row["max_error"], flush=True)
    for filename, data in zip(("summary", "stages", "threads", "accuracy", "runs"),
                              (summary, timings, threads, accuracy, repeats)):
        write(out/(filename+".csv"), data)
    plot(out, summary, curves)


def plot(out, rows, curves):
    """显示全范围和低虚警区的排序反转，另列吞吐、等待与位置分布。"""
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    navy, teal = "#172f46", "#007a6c"
    colors = ["#365ca8", "#c75224", "#8545ad", "#ad7112", "#427f97", "#8b6962", teal]
    labels = ["A   逐行 Z", "B   原始距离", "C   中位数 / MAD", "D   截尾统计",
              "E   历史 EMA", "F   历史分位数", "G   位置偏差"]
    mpl.rcParams.update({"font.family": "Noto Sans CJK SC", "font.size": 11,
                         "text.color": navy, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c8d3dc", "axes.labelcolor": navy, "axes.titleweight": "bold",
                         "xtick.color": navy, "ytick.color": navy, "axes.titlepad": 12,
                         "figure.facecolor": "#f5f8fb", "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.8))
    fig.subplots_adjust(left=.103, right=.956, bottom=.08, top=.835, wspace=.34, hspace=.44)
    fig.text(.055, .935, "Beach   /   低虚警区与整体 ROC 的最优方案不同", fontsize=21, weight="bold")
    fig.text(.055, .89, "D20   ·   K16   ·   6+2   /   2,974 行，包含全部 452 个位置   /   横纵轴均为百分比", color="#48627a")
    for ax, title in zip(axes[0], ["全范围 ROC", "低虚警区放大（横轴为对数刻度）"]):
        ax.set_title(title, loc="left")
        ax.set(xlabel="虚警率（%）", ylabel="召回率（%）")
        ax.grid(alpha=.2)
        for i, (x, y) in enumerate(curves.values()):
            ax.plot(100*x, 100*y, color=colors[i], label=labels[i],
                    lw=2.1 if i in [0, 1, 2, 6] else 1.3)
    axes[0, 0].set(xlim=(0, 100), ylim=(0, 101))
    axes[0, 0].legend(loc="lower right", frameon=False, fontsize=9, ncol=2)
    axes[0, 1].set(xscale="log", xlim=(.005, 1), ylim=(0, 41))
    axes[0, 1].set_xticks([.01, .03, .1, .3, 1], labels=["0.01", "0.03", "0.1", "0.3", "1"])
    axes[0, 1].axvline(.1, ls="--", lw=1, color=navy, alpha=.5)

    def bars(ax, values, title, fmt, maximum):
        ax.set_title(title, loc="left")
        bar = ax.barh(labels, values, color=colors, height=.64)
        ax.bar_label(bar, labels=[format(v, fmt) for v in values], padding=5, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0, maximum)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=10)

    bars(axes[1, 0], [100*r["recall_0.001"] for r in rows], "虚警率 0.1% 下的召回率（%）", ".3f", 23)
    bars(axes[1, 1], [r["edge_fp_0.001"] for r in rows], "1,322 个误报中来自前三个位置的数量", ",d", 1600)
    fig.savefig(out/"detection.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.8))
    fig.subplots_adjust(left=.125, right=.965, bottom=.07, top=.815, wspace=.38, hspace=.34)
    fig.text(.055, .93, "Beach   /   评分成本、等待与实时性能", fontsize=21, weight="bold")
    fig.text(.055, .879, "每组 35 轮无探针吞吐，104,090 行独立延迟样本，14 轮阶段记录   /   7800X3D", color="#48627a")
    for ax, (key, title, fmt) in zip(axes.flat, [
            ("lines_s", "吞吐量中位数（行/s）", ",.0f"), ("p999_us", "单行 P99.9（μs）", ".2f"),
            ("calibration_us", "分数处理区间（μs/行，含读钟）", ".3f"), ("wait_pct", "八线程显式等待占比（%）", ".2f")]):
        v = [r[key] for r in rows]
        bars(ax, v, title, fmt, 1.24*max(v))
    fig.savefig(out/"performance.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
