from utils.data_paths import resolve_data_path
import argparse
from pathlib import Path
import yaml
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt
from utils.metrics import calc_auc_dt, calc_auc_ft
from sklearn.metrics import accuracy_score, recall_score, precision_score, \
    f1_score, roc_curve, roc_auc_score, confusion_matrix


def visualise_results(config: dict, *, run_dir=Path("results")):
    """
    """
    # 加载异常标注
    mask_dir = config["MASK_DIR"]

    # 根据配置加载标注掩膜，必要时沿扫描方向翻转
    if config["REVERSE"] is False:
        hsi_mask = np.load(resolve_data_path(mask_dir))
    else:
        hsi_mask = np.flip(np.load(resolve_data_path(mask_dir)), axis=1)
    y_true = hsi_mask.flatten()

    # 遍历各算法的结果文件
    roc_dict = {}
    metrics_dict = {}
    metrics_df = None
    print("Aggregating model results...")
    for filename in tqdm(sorted(run_dir.glob("detection_results_*.pkl"))):
        with open(filename, 'rb') as f:
            results_dict = pickle.load(f)

        # 从结果文件名提取算法名称
        model = filename.stem.removeprefix("detection_results_")

        # 将每行处理耗时换算为每秒处理行数
        metrics_dict["avg_lps"] = np.mean(1 / np.array(results_dict["times"]))
        metrics_dict["std_lps"] = np.std(1 / np.array(results_dict["times"]))

        # 获取检测结果图或掩膜
        detection_results = np.nan_to_num(np.array(results_dict["md_maps"])).mean(axis=0)

        # 保存预测掩膜
        threshold = config[model]["threshold"]
        plt.imsave(run_dir / f"detection_map_{model}.png",
                   np.where(detection_results > threshold, 1, 0),
                   format="png",
                   cmap="hot")

        plt.imsave(run_dir / f"md_map_{model}.png",
                   detection_results,
                   format="png",
                   cmap="turbo")

        # 按配置跳过后续指标计算，比如只需要生成热力图时
        if config["SKIP_METRICS"]:
            continue

        # 遍历异常分数图并计算评价指标
        tpr_list, fpr_list, auc_list = [], [], []
        auc_dt_list, auc_ft_list, auc_TD_list, auc_BS_list = [], [], [], []
        f1_list, precision_list, recall_list = [], [], []
        tp_list, fp_list, tn_list, fn_list = [], [], [], []
        accuracy_list = []
        for md_map in results_dict["md_maps"]:
            md = np.nan_to_num(md_map).flatten()

            # 计算 ROC 曲线
            fpr, tpr, thresholds = roc_curve(y_true, md)
            fpr_list.append(fpr)
            tpr_list.append(tpr)

            # 计算 ROC 曲线下面积及相关指标
            auc = roc_auc_score(y_true, md)
            auc_list.append(auc)

            auc_dt = calc_auc_dt(tpr, thresholds)
            auc_dt_list.append(auc_dt)

            auc_ft = calc_auc_ft(fpr, thresholds)
            auc_ft_list.append(auc_ft)

            auc_TD = (auc + auc_dt) / 2
            auc_TD_list.append(auc_TD)

            auc_BS = (auc - auc_ft + 1) / 2
            auc_BS_list.append(auc_BS)

            # 根据阈值生成二值预测并计算分类指标
            y_pred = np.where(md > threshold, 1, 0)
            f1_list.append(f1_score(y_true, y_pred))
            precision_list.append(precision_score(y_true, y_pred))
            recall_list.append(recall_score(y_true, y_pred))
            accuracy_list.append(accuracy_score(y_true, y_pred))

            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            tn_list.append(int(tn))
            fp_list.append(int(fp))
            fn_list.append(int(fn))
            tp_list.append(int(tp))

        # 选取公共的假正率（FPR）采样点用于插值，例如 100 个等距点
        fpr_mean = np.linspace(0, 1, 1000)

        # 将各次实验的真正率（TPR）插值到同一组 FPR 采样点
        tprs_interpolated = []
        for fpr, tpr in zip(fpr_list, tpr_list):
            tpr_interpolated = np.interp(fpr_mean, fpr, tpr)
            tprs_interpolated.append(tpr_interpolated)

        # 将列表转成数组以便计算
        tprs_interpolated = np.array(tprs_interpolated)

        # 计算多次实验的 TPR 均值和标准差
        tpr_mean = np.mean(tprs_interpolated, axis=0)
        tpr_std = np.std(tprs_interpolated, axis=0)

        # 汇总 ROC 结果
        metrics_dict["mean_auc"] = np.mean(auc_list)
        metrics_dict["std_auc"] = np.std(auc_list)
        roc_dict[f"{model}"] = {"fpr": fpr_mean,
                                "tpr": tpr_mean,
                                "tpr_std": tpr_std,
                                "auc": np.mean(auc_list),
                                "auc_std": np.std(auc_list)}

        # 其他 AUC 指标
        metrics_dict["mean_auc_dt"] = np.mean(auc_dt_list)
        metrics_dict["std_auc_dt"] = np.std(auc_dt_list)
        metrics_dict["mean_auc_ft"] = np.mean(auc_ft_list)
        metrics_dict["std_auc_ft"] = np.std(auc_ft_list)
        metrics_dict["mean_auc_td"] = np.mean(auc_TD_list)
        metrics_dict["std_auc_td"] = np.std(auc_TD_list)
        metrics_dict["mean_auc_bs"] = np.mean(auc_BS_list)
        metrics_dict["std_auc_bs"] = np.std(auc_BS_list)

        # 根据阈值生成二值预测并计算分类指标
        metrics_dict["f1_score"] = np.mean(f1_list)
        metrics_dict["recall"] = np.mean(recall_list)
        metrics_dict["precision"] = np.mean(precision_list)
        metrics_dict["accuracy"] = np.mean(accuracy_list)

        metrics_dict["true_negative"] = int(np.mean(tn_list))
        metrics_dict["false_positive"] = int(np.mean(fp_list))
        metrics_dict["false_negative"] = int(np.mean(fn_list))
        metrics_dict["true_positive"] = int(np.mean(tp_list))

        # 用第一组结果初始化 DataFrame
        if metrics_df is None:
            metrics_df = pd.DataFrame.from_dict(metrics_dict,
                                                orient="index",
                                                columns=[model])
        # 从第二组结果开始，每组添加一列
        else:
            metrics_df[model] = metrics_dict

    if metrics_df is None:
        return

    # 转置 DataFrame，使每行对应一个算法
    metrics_df = metrics_df.T
    metrics_df.index.name = "Model"

    # 将汇总表写入 CSV 文件
    metrics_df.round(3).to_csv(run_dir / "formatted_results.csv")

    # 绘制 ROC 曲线
    plt.figure(figsize=(10, 10))

    # 对 ROC 曲线降采样后绘图
    downsampled_data = {}
    palette = sns.color_palette("Set1", n_colors=len(roc_dict)+5)  # 使用 Set1 调色板
    palette = [palette[i] for i in range(len(palette)) if i != 5]  # 跳过黄色
    for i, model_name in enumerate(roc_dict.keys()):
        # 自定义图例中显示的算法名称
        if model_name == "erx":
            custom_name = "ERX"
            colour = palette[0]
            linestyle = "-"
        elif model_name == "lbl_ad":
            custom_name = "LBL-AD"
            colour = palette[1]
            linestyle = "--"
        elif model_name == "rx_bil":
            custom_name = "RX-BIL"
            colour = palette[2]
            linestyle = "-."
        elif model_name == "rx_baseline":
            custom_name = "RX Baseline"
            colour = palette[3]
            linestyle = ":"
        elif model_name == "rt_ck_rxd":
            custom_name = "RT-CK-RXD"
            colour = palette[4]
            linestyle = "-"
        else:
            custom_name = model_name
            colour = palette[i + 5]
            linestyle = "-"

        # 对 ROC 曲线数据降采样
        fpr, tpr = roc_dict[model_name]["fpr"], roc_dict[model_name]["tpr"]
        tpr_std = roc_dict[model_name]["tpr_std"]
        indices = np.linspace(0, len(fpr) - 1, num=1000).astype(int)
        fpr, tpr = fpr[indices], tpr[indices]

        # 绘制降采样后的 ROC 曲线
        auc = str(np.round(roc_dict[model_name]["auc"], 3))
        auc_std = str(np.round(roc_dict[model_name]["auc_std"], 3))
        sns.lineplot(x=fpr,
                     y=tpr,
                     label=f"{custom_name}",
                     color=colour,
                     linestyle=linestyle,
                     linewidth=3,
                     alpha=0.8)
        plt.fill_between(fpr, tpr-tpr_std, tpr+tpr_std, color=colour, alpha=0.3)

        # 将降采样后的 FPR 和 TPR 存入字典
        downsampled_data[f'{model_name}_fpr'] = fpr
        downsampled_data[f'{model_name}_tpr'] = tpr

    # 将字典转为 DataFrame 后转置
    downsampled_df = pd.DataFrame(downsampled_data)

    # 将转置后的降采样数据写入 CSV 文件
    downsampled_df.to_csv(run_dir / "roc_results.csv", index=False)

    # 绘制随机猜测对应的对角线
    plt.plot([0, 1], [0, 1], color='black', lw=3, linestyle='--', alpha=0.3)

    # 设置坐标轴范围和标签
    plt.xlim([0.0, 1.0])
    plt.xticks(fontsize=26)
    plt.ylim([0.0, 1.0])
    plt.yticks(fontsize=26)
    plt.xlabel('False Positive Rate', fontsize=26)
    plt.ylabel('True Positive Rate', fontsize=26)
    plt.legend(loc="lower right", title=None, fontsize=26, title_fontsize=26, frameon=True)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # 显示图形
    plt.savefig(run_dir / "roc_curve.png")
    return None


def visualise_boxplots(config: dict, *, run_dir=Path("results")):
    """
        """
    # 加载异常标注
    mask_dir = config["MASK_DIR"]

    # 根据配置加载标注掩膜，必要时沿扫描方向翻转
    if config["REVERSE"] is False:
        hsi_mask = np.load(resolve_data_path(mask_dir))
    else:
        hsi_mask = np.flip(np.load(resolve_data_path(mask_dir)), axis=1)

    # 遍历各算法的结果文件
    data = []
    for filename in tqdm(sorted(run_dir.glob("detection_results_*.pkl"))):
        with open(filename, 'rb') as f:
            results_dict = pickle.load(f)

        # 从结果文件名提取算法名称
        model_name = filename.stem.removeprefix("detection_results_")
        # 自定义图例中显示的算法名称
        if model_name == "erx":
            model_name = "ERX"
        elif model_name == "lbl_ad":
            model_name = "LBL-AD"
        elif model_name == "rx_bil":
            model_name = "RX-BIL"
        elif model_name == "rx_baseline":
            model_name = "RX Baseline"
            linestyle = ":"
        elif model_name == "rt_ck_rxd":
            model_name = "RT-CK-RXD"

        # 获取检测结果图或掩膜
        md_map = np.nan_to_num(np.array(results_dict["md_maps"])).mean(axis=0)

        # 将距离值缩放到 [0, 1]
        distance_values_normalized = (md_map - md_map.min()) / (md_map.max() - md_map.min())

        # 将数组展平
        distance_values_flat = distance_values_normalized.flatten()
        mask_flat = hsi_mask.flatten()

        # 加入数据列表
        data.append(pd.DataFrame({
            'Distance': distance_values_flat,
            'Mask': mask_flat,
            'Model': [model_name] * len(distance_values_flat)
        }))

    # 合并所有 DataFrame
    combined_data = pd.concat(data)

    # 准备画布
    plt.figure(figsize=(18, 9))

    # 用 Seaborn 绘制箱线图
    sns.boxplot(x='Model',
                y='Distance',
                hue='Mask',
                data=combined_data,
                hue_order=[0, 1],  # 指定颜色分组的显示顺序
                dodge=True,  # 按颜色分组并排显示箱线图
                palette={0: 'blue', 1: 'red'},  # 自动选用调色板
                boxprops=dict(alpha=.7),
                whis=(0, 100),
                showfliers=True)  # 按颜色分组并排显示箱线图

    # 调整图形样式
    plt.ylabel("Normalised Mahalanobis Distance", fontsize=26)
    plt.xlabel(None, fontsize=26)
    plt.xticks(fontsize=26)
    plt.yticks(fontsize=26)
    plt.ylim(0, 1)  # 将 y 轴范围限制在 [0, 1]

    # 自定义图例标签和颜色
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=(0, 0, 1, 0.5), label='Background'),
        plt.Rectangle((0, 0), 1, 1, color=(1, 0, 0, 0.5), label='Anomalies')
    ]
    plt.legend(handles=handles, loc='upper right', fontsize=26, frameon=True)

    # 显示图形
    plt.tight_layout()
    plt.savefig(run_dir / "boxplots.png")


def main():
    parser = argparse.ArgumentParser(description="Plot one detection experiment run.")
    parser.add_argument("--run-dir", type=Path, help="Results directory. Defaults to the latest completed run.")
    args = parser.parse_args()
    run_dir = args.run_dir
    if run_dir is None:
        completed = Path("results").glob("????-??-??/*/COMPLETE")
        run_dir = max((marker.parent for marker in completed), default=Path("results"))
    if not any(run_dir.glob("detection_results_*.pkl")):
        parser.error(f"No detection result files in {run_dir}")
    config_path = run_dir / "config_detection.yaml"
    if not config_path.is_file():
        config_path = Path("config_detection.yaml")
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    # 绘制数值结果并保存图形
    print(f"Results directory: {run_dir}")
    visualise_results(config=config, run_dir=run_dir)
    visualise_boxplots(config=config, run_dir=run_dir)
    return None


if __name__ == '__main__':
    main()
