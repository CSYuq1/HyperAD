"""Beach B16 全幅边缘审计。通过 scripts/benchmarks/erx_edge.sh 生成输入。"""
import csv
import hashlib
from pathlib import Path
import re
import sys

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.metrics import average_precision_score, roc_auc_score


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def layout(scan, header):
    root = Path("data/beach_dataset")
    for name, expected in [("hsi", "07da5b9825f60acd4ef57d85f4cd99b9"),
                           ("mask", "a07e4746f598d42a7e4e89208c831ea6")]:
        with (root / f"beach_{name}.npy").open("rb") as f:
            actual = hashlib.file_digest(f, "md5").hexdigest()
        print(name, actual)
        if actual != expected:
            raise ValueError("Different version from Zenodo 13370800")
    raw = np.load(root / "beach_hsi.npy", mmap_mode="r").transpose(1, 0, 2)
    mask = np.load(root / "beach_mask.npy").T.astype(bool)
    bil = np.load(root / "beach_hsi_bil.npy", mmap_mode="r").transpose(0, 2, 1)
    with scan.open("rb") as f:
        line = f.readline()
        if list(map(float, line.split())) != [3072, 452, 108, 20, 99, .1, 1]:
            raise ValueError(line)
        w = np.fromfile(f, "<f8", 2160).reshape(20, 108)
        x = np.memmap(f, "<f8", "r", f.tell(), raw.shape)
    for a in range(0, len(x), 64):
        chunk = slice(a, a+64)
        np.testing.assert_array_equal(x[chunk], raw[chunk])
        np.testing.assert_array_equal(bil[chunk], raw[chunk])
        if not np.isfinite(x[chunk]).all():
            raise ValueError("Nonfinite samples")
    print("NPY = BIL = scan, finite elements", raw.size)
    # 从编译器实际使用的生成头解析两路加法，独立核对回放权重。
    source = header.read_text()
    scale = float.fromhex(re.search(r'double scale = ([^;]+);', source)[1])
    matrix = np.zeros_like(w)
    for body, j in re.findall(r'double a = 0, b = 0;(.+?)y\[(\d+)\] = a \+ b;', source, re.S):
        for sign, index in re.findall(r'\+= (-?)scale \* x\[(\d+)\]', body):
            matrix[int(j), int(index)] += -scale if sign else scale
    np.testing.assert_array_equal(w, matrix)
    print("AOT formula weights match, nonzeros", np.count_nonzero(w))
    return x, w, mask[98:]


def replay(z, exclude=0):
    """逐行整块离差积，使用前一版模型，更新从下一行生效。"""
    dim = z.shape[-1]
    eye = np.eye(dim)*1e-5
    dist = np.empty((2974, 452))
    centered = np.empty_like(dist)
    for i, row in enumerate(z):
        if i >= 98:
            delta = row-mean
            centered[i-98] = np.linalg.norm(delta, axis=1)
            dist[i-98] = np.linalg.norm(solve_triangular(
                factor, delta.T, lower=True, check_finite=False), axis=0)
        if i < 98 or (i-98) % 16 == 0:
            part = row[exclude:]
            mu = part.mean(0)
            d = part-mu
            c = d.T@d/(len(part)-1)+eye
            if i == 0:
                mean, cov = mu, c
            else:
                mean += .1*(mu-mean)
                cov += .1*(c-cov)
            factor = np.linalg.cholesky(cov+eye)
    return centered, dist


def normalize(d):
    return (d-d.mean(1, keepdims=True))/d.std(1, keepdims=True)


def metrics(name, y, mask, offset=0):
    bg = y[~mask]
    row = dict(case=name, auc=roc_auc_score(mask.ravel(), y.ravel()),
               ap=average_precision_score(mask.ravel(), y.ravel()), positives=int(mask.sum()),
               negatives=len(bg))
    for fpr in (.01, .001, .0001):
        threshold = np.quantile(bg, 1-fpr)
        positive = y > threshold
        fp = (positive & ~mask).sum(0)
        tp = (positive & mask).sum()
        for key, v in dict(threshold=threshold, tp=tp, fp=fp.sum(), recall=tp/mask.sum(),
                           edge_fp=fp[:max(0, 3-offset)].sum()).items():
            row[f"{key}_{fpr}"] = v
    return row


def run(out, scan, header):
    x, w, m = layout(scan, header)
    z = x@w.T
    projected, dist = replay(z)
    score = normalize(dist)
    for name, y in [("distance", dist), ("normalized", score)]:
        actual = np.fromfile(out/name/"B16/scores.bin", "<f8").reshape(3072, 452)
        np.testing.assert_array_equal(actual[:98], -12345.)
        np.testing.assert_allclose(y, actual[98:], atol=1e-9, rtol=1e-9)
        print(name, "max abs error", abs(actual[98:]-y).max())
    raw, full = replay(x)
    print("argmax edge lines", [int((y.argmax(1)<3).sum()) for y in (raw, projected, full, dist, score)])
    print("argmax changed after normalization", (score.argmax(1)!=dist.argmax(1)).sum())
    print("fraction variance from edge median", np.median(
        (score[:, :3]**2).sum(1)/452))
    specs = np.median(x[98:, :16], axis=0)
    diff = specs[:3]-np.median(specs[5:16], axis=0)
    print("fraction excess squared energy bands 54-107", (diff[:, 54:]**2).sum(1)/(diff**2).sum(1))
    series = dict(raw_l2=raw, projected_l2=projected, full_md=full, d20_md=dist, normalized=score)
    rows = []
    for j in [*range(452), "bg3+", "target"]:
        sel = (slice(None), j) if isinstance(j, int) else (m if j=="target" else ~m & (np.arange(452)>=3))
        rows.append(dict(pixel=j, **{key: np.median(v[sel]) for key, v in series.items()}))
    save(out/"positions.csv", rows)
    save(out/"spectra.csv", [dict(band=k, **{f"p{j}": specs[j,k] for j in range(16)}) for k in range(108)])
    # 三个诊断对照分别改变评价区、归一化区、建模区；不用于选择正式测试区域。
    sub = m[:, 3:]
    _, retrained = replay(z, 3)
    tests = [metrics("full108_z", normalize(full), m), metrics("d20_md", dist, m),
             metrics("B16", score, m), metrics("eval_only_3+", score[:, 3:], sub, 3),
             metrics("norm_eval_3+", normalize(dist[:, 3:]), sub, 3),
             metrics("fit_norm_eval_3+", normalize(retrained[:, 3:]), sub, 3)]
    save(out/"metrics.csv", tests)
    fp = (~m) & (score > np.quantile(score[~m], .999))
    print("fp by position", [(int(j),int(fp[:, j].sum())) for j in np.flatnonzero(fp.any(0))])
    np.savez_compressed(out/"plot_data.npz", specs=specs, image=x[98:, :16, 80].T,
                        edge=score[:, :16].T, fp=fp.sum(0), **{k:np.median(v, axis=0) for k,v in series.items()})





def plot(out):
    """从审计产物绘制原始光谱、扫描空间分布和归一化对照。"""
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    navy, orange, gold, blue, teal = "#162f46", "#c84925", "#d48a18", "#365fb1", "#008274"
    mpl.rcParams.update({"font.family": "Noto Sans CJK SC", "font.size": 11, "text.color": navy,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#becad2",
                         "axes.labelcolor": navy, "xtick.color": navy, "ytick.color": navy,
                         "axes.titleweight": "bold", "axes.titlesize": 14, "axes.titlepad": 12,
                         "axes.unicode_minus": False, "figure.facecolor": "#f5f8fa"})
    z = np.load(out/"plot_data.npz")
    cmap = LinearSegmentedColormap.from_list("hsi", ["#122943", "#197a87", "#87d6c1", "#ffde86", "#ec542f"])
    fig = plt.figure(figsize=(14, 9))
    fig.text(.064, .932, "Beach   /   前三个位置在原始数据里就有持续的高值", fontsize=22, weight="bold")
    fig.text(.065, .888, "B16   ·   2,974 条有效扫描线   /   每条 452 个像素   /   位置与波段从 0 编号", color="#496276")
    grid = fig.add_gridspec(2, 2, left=.066, right=.956, top=.81, bottom=.09, hspace=.53, wspace=.24)
    ax = fig.add_subplot(grid[0, 0])
    ax.set_title("01   原始光谱随波段的变化", loc="left")
    for j, c in zip([0, 1, 2, 3, 5], [orange, gold, blue, teal, navy]):
        ax.plot(z["specs"][j], lw=2, color=c, label=f"位置 {j}")
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=10)
    ax.set(xlim=(0, 107), ylabel="原始值的跨行中位数", xlabel="波段索引")
    ax.grid(axis="y", alpha=.2)
    for i, (data, title, lo, hi) in enumerate([
            (z["image"], "02   原始波段 80，前 16 个位置", 0, 50),
            (z["edge"], "03   D20 马氏距离逐行标准化后", -1, 13)]):
        ax = fig.add_subplot(grid[0, 1] if not i else grid[1, 0])
        ax.set_title(title, loc="left")
        im = ax.imshow(data, cmap=cmap, aspect="auto", interpolation="nearest",
                       extent=(98.5, 3072.5, 15.5, -.5), vmin=lo, vmax=hi)
        ax.axhline(2.5, color="white", ls="--", lw=1.1)
        ax.set(yticks=[0, 2, 5, 10, 15], xticks=[99, 750, 1500, 2250, 3072],
               xlabel="原始扫描行号（从 1 开始）", ylabel="线内位置")
        fig.colorbar(im, ax=ax, fraction=.035, pad=.03, extend="both")
    ax = fig.add_subplot(grid[1, 1])
    ax.set_title("04   虚警率 0.1% 时的误报像素分布", loc="left")
    fp = z["fp"]
    bars = ax.barh(["位置 0", "位置 1", "位置 2", "其余 449 个位置"],
                   [*fp[:3], fp[3:].sum()], color=[orange, gold, blue, teal], height=.56)
    ax.set(xlim=(0, 870), xlabel="误报像素数")
    ax.invert_yaxis()
    ax.bar_label(bars, padding=6, weight="bold")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_position([.625, .09, .332, .286])
    fig.savefig(out/"edge.png", dpi=150)
    plt.close(fig)

    # 在完全相同的有效区比较原始马氏距离和逐行标准化后的全局 ROC。
    from sklearn.metrics import roc_curve
    mask = np.load("data/beach_dataset/beach_mask.npy").T[98:].ravel().astype(bool)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.7))
    fig.subplots_adjust(left=.069, right=.967, bottom=.16, top=.69, wspace=.26)
    fig.text(.065,.88,"逐行归一化保留行内次序，却改变了跨行排名", fontsize=21, weight="bold")
    fig.text(.066,.80,"同一份 C++ B16 输出，分别关闭和开启归一化   /   所有标注和边缘像素均保留", color="#496276")
    for ax, (xlim, ylim, title) in zip(axes, [((0, 100), (0, 101), "全范围 ROC"),
                                                ((0, 1), (0, 40), "低虚警区放大")]):
        ax.set_title(title, loc="left")
        ax.set(xlim=xlim, ylim=ylim, xlabel="虚警率（%）", ylabel="检测率（%）")
        ax.grid(alpha=.2)
    for key, label, color in [("distance","原始马氏距离",teal),("normalized","逐行归一化",orange)]:
        y = np.fromfile(out/key/"B16/scores.bin", "<f8")[98*452:]
        fpr, tpr, _ = roc_curve(mask, y)
        for ax in axes:
            ax.plot(fpr*100,tpr*100,lw=2,color=color,label=label)
        recall = 100*np.mean(y[mask]>np.quantile(y[~mask],.999))
        axes[1].scatter(.1,recall,color=color,s=42,zorder=4,clip_on=False)
        axes[1].annotate(f"{recall:.3f}%",(.1,recall),xytext=(8,7),textcoords="offset points",color=color)
    axes[1].axvline(.1, ls="--", color=navy, alpha=.4)
    axes[0].legend(loc="lower right", frameon=False)
    fig.savefig(out/"roc.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
    plot(Path(sys.argv[1]))
