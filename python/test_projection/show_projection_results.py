from utils.data_paths import resolve_data_path
import yaml
import pickle
import numpy as np
import pandas as pd
from glob import glob
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt
from utils.metrics import calc_auc_dt, calc_auc_ft
from sklearn.metrics import accuracy_score, recall_score, precision_score, \
    f1_score, roc_curve, roc_auc_score, confusion_matrix


def visualise_detection_results(config: dict):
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
    threshold = config["THRESHOLD"]
    for filename in tqdm(glob("results/projection_results_*.pkl")):
        with open(filename, 'rb') as f:
            results_dict = pickle.load(f)

        # 从结果文件名提取算法名称
        n_projdims = results_dict["n_projdims"]
        if n_projdims is not None:
            n_projdims = int(n_projdims)
            model_name = n_projdims
        else:
            n_projdims = 999
            model_name = "No SRP"

        # 将每行处理耗时换算为每秒处理行数
        metrics_dict["avg_lps"] = np.mean(1 / np.array(results_dict["times"]))
        metrics_dict["std_lps"] = np.std(1 / np.array(results_dict["times"]))

        # 获取检测结果图或掩膜
        detection_results = np.nan_to_num(np.array(results_dict["md_maps"])).mean(axis=0)

        # 保存预测掩膜
        plt.imsave(f"results/detection_map_{model_name}.png",
                   np.where(detection_results > threshold, 1, 0),
                   format="png",
                   cmap="hot")

        plt.imsave(f"results/md_map_{model_name}.png",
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

            # 计算 ROC 曲线下面积（AUC）
            auc = roc_auc_score(y_true, md)
            auc_list.append(auc)

            auc_dt = calc_auc_dt(tpr, thresholds)
            auc_dt_list.append(auc_dt)

            auc_ft = calc_auc_ft(fpr, thresholds)
            auc_ft_list.append(auc_ft)

            auc_TD = auc + auc_dt
            auc_TD_list.append(auc_TD)

            auc_BS = auc - auc_ft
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
        roc_dict[n_projdims] = {"fpr": fpr_mean,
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
                                                columns=[n_projdims])
        # 从第二组结果开始，每组添加一列
        else:
            metrics_df[n_projdims] = metrics_dict

    # 转置 DataFrame，使每行对应一个算法
    metrics_df = metrics_df.T
    metrics_df.index.name = "n_projdims"

    # 将汇总表写入 CSV 文件
    metrics_df.round(3).to_csv("results/formatted_results.csv")

    # ------------------------------------------------------------------------------------------------------------------
    # 绘制 ROC 曲线
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 10))

    # 对 ROC 曲线降采样后绘图
    downsampled_data = {}
    palette = sns.color_palette("Set1", n_colors=len(roc_dict)*2)  # 使用 Set1 调色板
    palette = [palette[i] for i in range(len(palette)) if i != 5]  # 跳过黄色
    linestyles = ['-', '--', '-.', ':']
    for i, n_projdims in enumerate(sorted(roc_dict.keys())): #enumerate([1, 3, 5, 10, 20, 30, 50, 999]): #
        colour = palette[i]
        linestyle = linestyles[i % len(linestyles)]

        # 对 ROC 曲线数据降采样
        fpr, tpr = roc_dict[n_projdims]["fpr"], roc_dict[n_projdims]["tpr"]
        tpr_std = roc_dict[n_projdims]["tpr_std"]
        indices = np.linspace(0, len(fpr) - 1, num=1000).astype(int)
        fpr, tpr = fpr[indices], tpr[indices]

        # 绘制降采样后的 ROC 曲线
        #auc = str(np.round(roc_dict[n_projdims]["auc"], 3))
        #auc_std = str(np.round(roc_dict[n_projdims]["auc_std"], 3))
        if n_projdims == 999:
            n_projdims = "No SRP"
        sns.lineplot(x=fpr,
                     y=tpr,
                     label=f"{n_projdims}",
                     color=colour,
                     linestyle=linestyle,
                     linewidth=3,
                     alpha=0.8)

        # 绘制误差范围
        if config["SHOW_STD_ON_ROC"]:
            plt.fill_between(fpr, tpr - tpr_std, tpr + tpr_std, color=colour, alpha=0.3)

        # 将降采样后的 FPR 和 TPR 存入字典
        downsampled_data[f'{n_projdims}_fpr'] = fpr
        downsampled_data[f'{n_projdims}_tpr'] = tpr

    # 将字典转为 DataFrame 后转置
    downsampled_df = pd.DataFrame(downsampled_data)

    # 将转置后的降采样数据写入 CSV 文件
    downsampled_df.to_csv('results/roc_results.csv', index=False)

    # 绘制随机猜测对应的对角线
    plt.plot([0, 1], [0, 1], color='black', lw=2, linestyle='--', alpha=0.3)

    # 设置坐标轴范围和标签
    plt.xlim([0.0, 1.0])
    plt.xticks(fontsize=26)
    plt.ylim([0.0, 1.0])
    plt.yticks(fontsize=26)
    plt.xlabel('False Positive Rate', fontsize=26)
    plt.ylabel('True Positive Rate', fontsize=26)
    plt.legend(loc="lower right", title=r"SRP Dims ($d$)", fontsize=26, title_fontsize=26, frameon=True)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # 显示图形
    plt.savefig("results/roc_curve.png")

    # ------------------------------------------------------------------------------------------------------------------
    # 绘制速度曲线
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    # 将筛选后的数据整理成 DataFrame
    speed_df = metrics_df[["avg_lps", "std_lps"]].sort_index()

    # 绘制速度曲线
    sns.lineplot(x=speed_df.index, y=speed_df["avg_lps"], alpha=0.8)
    plt.fill_between(speed_df.index,
                     speed_df['avg_lps'] - speed_df['std_lps'], speed_df['avg_lps'] + speed_df['std_lps'], alpha=0.3)

    # 设置坐标轴范围和标签
    ax.set_xlabel("Number of Projected Dimensions", fontsize=22)
    ax.tick_params(axis='x', labelsize=20)

    # 设置 x 轴的线性刻度
    linear_ticks = np.arange(0, max(speed_df.index) + 5, step=10)
    ax.set_xticks(linear_ticks)
    ax.set_xticklabels([f"{int(x)}" for x in linear_ticks])

    # 将 y 轴设为对数刻度
    #ax.set_yscale("log")
    ax.set_ylabel('Speed (Lines per Second)', fontsize=22)
    ax.tick_params(axis='y', labelsize=20)

    # 设置 y 轴范围
    ax.set_ylim(0)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    # 显示图形
    plt.savefig("results/dataset_speed_comparison.png")
    return None


def visualise_speed_results(config: dict):
    """
    """
    for filename in glob("results/speed_results_*.pkl"):
        with open(filename, 'rb') as f:
            speed_dict = pickle.load(f)
            # 投影维数为 null 时保留所有输入波段，跳过稀疏随机投影。
            lps_dict = {config["N_BANDS"] if key is None else int(key): np.mean(1 / np.array(value))
                        for key, value in speed_dict.items()}
            std_dict = {config["N_BANDS"] if key is None else int(key): np.std(1 / np.array(value))
                        for key, value in speed_dict.items()}

            # 将每行处理耗时换算为每秒处理行数
            lps_df = pd.DataFrame(data={"avg_lps": lps_dict, "std_lps": std_dict})

    # ------------------------------------------------------------------------------------------------------------------
    # 绘制速度曲线
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    # 绘制速度曲线
    sns.lineplot(x=lps_df.index,
                 y=lps_df["avg_lps"],
                 alpha=0.8)
    plt.fill_between(lps_df.index,
                     lps_df["avg_lps"] - lps_df["std_lps"],
                     lps_df["avg_lps"] + lps_df["std_lps"],
                     alpha=0.3)

    # 设置坐标轴范围和标签
    ax.set_xlabel("Number of Projected Dimensions", fontsize=16)
    ax.tick_params(axis='x', labelsize=14)

    # 设置 x 轴的线性刻度
    linear_ticks = np.arange(0, max(lps_df.index) + 20, step=20)
    ax.set_xticks(linear_ticks)
    ax.set_xticklabels([f"{int(x)}" for x in linear_ticks])  # 设置 x 轴的线性刻度

    # 将 y 轴设为对数刻度
    # ax.set_yscale("log")
    ax.set_ylabel('Speed (Lines per Second)', fontsize=16)
    ax.tick_params(axis='y', labelsize=14)

    # 设置 y 轴范围
    ax.set_ylim(0)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    # 显示图形
    plt.savefig("results/general_speed_comparison.png")


def main():
    # 从当前目录读取实验配置
    with open("config_projection.yaml", "r") as config_file:
        config = yaml.safe_load(config_file)

    # 绘制数值结果并保存图形
    visualise_detection_results(config=config)
    if config["RUN_SPEED_TEST"]:
        visualise_speed_results(config=config)
    return None


if __name__ == '__main__':
    main()
