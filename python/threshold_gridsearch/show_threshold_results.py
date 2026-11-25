from utils.data_paths import resolve_data_path
import yaml
import pickle
import numpy as np
import pandas as pd
from glob import glob
from tqdm import tqdm
from sklearn.metrics import accuracy_score, recall_score, precision_score, \
    f1_score, roc_auc_score, confusion_matrix


def visualise_results(config: dict):
    """
    :param config: 阈值列表、标注文件路径等实验配置。
    :return:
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
    for filename in glob("results/threshold_results_*.pkl"):
        with open(filename, 'rb') as f:
            results_dict = pickle.load(f)

        # 从结果文件名提取算法名称
        model_name = filename.split("results_")[1].split(".")[0]

        # 准备用于汇总各阈值结果的 DataFrame
        metrics_df = None
        print(f"Calculating {model_name} threshold results...")
        for threshold in tqdm(config["THRESHOLD_LIST"]):
            # 创建空字典，用于保存当前阈值下的指标
            metrics_dict = {}

            # 按配置跳过后续指标计算，比如只需要生成热力图时
            if config.get("SKIP_METRICS", False):
                continue

            # 遍历异常分数图并计算评价指标
            tpr_list, fpr_list, auc_list = [], [], []
            f1_list, precision_list, recall_list = [], [], []
            tp_list, fp_list, tn_list, fn_list = [], [], [], []
            accuracy_list = []
            for md_map in results_dict["md_maps"]:
                md = np.nan_to_num(md_map).flatten()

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
                                                    columns=[threshold])
            # 从第二组结果开始，每组添加一列
            else:
                metrics_df[threshold] = metrics_dict

        # 转置 DataFrame，使每行对应一个候选阈值
        results_df = metrics_df.T
        results_df.index.name = "Threshold"

        # 将汇总表写入 CSV 文件
        results_df.round(3).to_csv(f"results/formatted_results_{model_name}.csv")
    return None


def main():
    # 从当前目录读取实验配置
    with open("config_threshold.yaml", "r") as config_file:
        config = yaml.safe_load(config_file)

    # 绘制数值结果并保存图形
    visualise_results(config=config)
    return None


if __name__ == '__main__':
    main()
