import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


def _calc_auc_vs_threshold(rates, thresholds):
    """沿用原先的积分顺序，对 ROC 曲线的有限阈值进行积分。

    较新版本的 scikit-learn 会在 ROC 阈值序列开头加入无穷大阈值。
    这个哨兵值在归一化后的阈值轴上没有对应的有限位置。
    """
    rates = np.asarray(rates, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    if rates.ndim != 1 or thresholds.ndim != 1 or rates.shape != thresholds.shape:
        raise ValueError("Rates and thresholds must be one-dimensional arrays of equal length.")

    finite = np.isfinite(thresholds)
    rates = rates[finite]
    thresholds = thresholds[finite]
    if thresholds.size < 2 or np.ptp(thresholds) == 0:
        return 0.0

    normalized_thresholds = (thresholds - thresholds.min()) / (thresholds.max() - thresholds.min())
    return float(np.trapezoid(rates, normalized_thresholds[::-1]))


def calc_auc_dt(tpr, thresholds):
    return _calc_auc_vs_threshold(tpr, thresholds)


def calc_auc_ft(fpr, thresholds):
    return _calc_auc_vs_threshold(fpr, thresholds)


def get_box_plot(md_map, mask, save_dir: str = None):
    # 将距离值缩放到 [0, 1]
    md_normalised = (md_map - md_map.min()) / (md_map.max() - md_map.min())

    # 将二维数组展平
    distance_values_flat = md_normalised.flatten()
    mask_flat = mask.flatten()

    # 整理绘图数据
    md_normal = distance_values_flat[mask_flat == 0]
    md_anomaly = distance_values_flat[mask_flat == 1]

    # 创建画布
    plt.figure(figsize=(8, 8))

    # 绘制箱线图
    sns.boxplot(data=[md_normal, md_anomaly],
                palette=[(0, 0, 1, 0.8), (1, 0, 0, 0.8)])

    # 设置坐标轴标签和标题
    plt.xticks([0, 1], ["Normal", "Anomalies"], fontsize=26)
    plt.yticks(fontsize=26)
    plt.ylabel("Distance Values", fontsize=26)

    # 保存图形
    if save_dir:
        plt.savefig(save_dir)
