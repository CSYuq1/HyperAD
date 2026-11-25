import argparse
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import ticker
import matplotlib.pyplot as plt
import yaml


def summarise_latency(result):
    line_rate = result.get("line_rate_hz")
    metrics = ["forward"]
    if line_rate is not None:
        metrics.extend(["start_lag", "line_to_score"])
    for model in result["time"]:
        repeats = result["latency"].get(model, [])
        cached = result.get("rx_baseline_source") if model == "rx_baseline" else None
        source = f"cached_{cached['kind']}" if cached else "measured"
        for metric in metrics:
            samples_ms = np.array([value for repeat in repeats for value in repeat[metric]]) * 1000
            p50, p95, p99 = np.percentile(samples_ms, [50, 95, 99]) if samples_ms.size else (None, None, None)
            yield {
                **result["params"],
                "model": model,
                "line_rate_hz": line_rate,
                "metric": metric,
                "samples": samples_ms.size,
                "p50_ms": p50,
                "p95_ms": p95,
                "p99_ms": p99,
                "source": source,
            }


def visualise_results(x_axis: str, drop_first_run: bool = False, *, run_dir=Path("results")):
    """
    :param x_axis: 用作横轴的数据尺寸参数（n_bands、n_pixels 或 n_lines）。
    :return:
    """
    run_dir = Path(run_dir)
    lps_df = None
    std_df = None
    latency_rows = []
    for filename in sorted(run_dir.glob("results_*.pkl")):
        with filename.open("rb") as f:
            results_dict = pickle.load(f)
            if "latency" in results_dict:
                latency_rows.extend(summarise_latency(results_dict))
            x_value = results_dict["params"][x_axis]
            speed_results = {key: np.mean(1 / np.array(value)) for key, value in results_dict["time"].items()}
            std_results = {key: np.std(1 / np.array(value)) for key, value in results_dict["time"].items()}

        # 用第一组结果初始化 DataFrame
        if lps_df is None:
            lps_df = pd.DataFrame.from_dict(speed_results,
                                              orient="index",
                                              columns=[x_value])
            std_df = pd.DataFrame.from_dict(std_results,
                                            orient="index",
                                            columns=[x_value])
        # 从第二组结果开始，每组添加一列
        else:
            lps_df[x_value] = speed_results
            std_df[x_value] = std_results

    if lps_df is None:
        raise FileNotFoundError(f"No saved speed results in {run_dir}")

    # 对各列排序
    lps_df = lps_df.reindex(sorted(lps_df.columns), axis=1)
    std_df = std_df.reindex(sorted(std_df.columns), axis=1)
    if drop_first_run:
        lps_df = lps_df.iloc[:, 1:]
        std_df = std_df.iloc[:, 1:]

    # 保存结果
    lps_df.to_csv(run_dir / "formatted_results.csv")
    if latency_rows:
        pd.DataFrame(latency_rows).to_csv(run_dir / "latency_results.csv", index=False)

    # 设置绘图参数
    if x_axis == "n_bands":
        x_label = "Number of Image Bands"
    elif x_axis == "n_pixels":
        x_label = "Number of Pixels per Line"
    elif x_axis == "n_lines":
        x_label = "Number of Lines in the Image"
    else:
        raise ValueError("X-AXIS value must be n_bands, n_pixels or n_lines.")

    # 计算平均每秒处理的扫描线数
    lps_df = lps_df.T.fillna(0)
    std_df = std_df.T.fillna(0)

    # 设置 Seaborn 绘图风格
    sns.set_theme(style="whitegrid")

    # 绘图
    fig, ax = plt.subplots(figsize=(10, 6))

    # 为每个算法绘制一条曲线
    palette = sns.color_palette("Set1", n_colors=lps_df.shape[1] + 5)  # 使用 Set1 调色板
    palette = [palette[i] for i in range(len(palette)) if i != 5]  # 跳过黄色
    for i, model_name in enumerate(lps_df.columns):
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
            colour = palette[i+5]
            linestyle = "-"
        sns.lineplot(x=lps_df.index,
                     y=lps_df[model_name],
                     label=custom_name,
                     color=colour,
                     linestyle=linestyle,
                     linewidth=3,
                     alpha=0.8)
        plt.fill_between(lps_df.index,
                         lps_df[model_name]-std_df[model_name],
                         lps_df[model_name]+std_df[model_name],
                         color=colour,
                         alpha=0.3)

    # 设置坐标轴范围和标签
    ax.set_xlabel(x_label, fontsize=18)
    ax.tick_params(axis='x', labelsize=18)
    ax.legend(title=None, fontsize=14, title_fontsize=16, loc='upper right')

    # 设置 x 轴的线性刻度
    linear_ticks = np.arange(0, lps_df.index.max() + 20, step=20)
    #linear_ticks = np.arange(0, 1600, step=300)
    ax.set_xticks(linear_ticks)
    ax.set_xticklabels([f"{int(x)}" for x in linear_ticks])

    # 将 y 轴设为对数刻度
    ax.set_yscale("log")
    ax.set_ylabel('Speed (Lines per Second)', fontsize=18)
    ax.tick_params(axis='y', labelsize=18)

    # 设置 y 轴范围
    ax.set_ylim(1, 1e4)

    # 用 ScalarFormatter 格式化两个坐标轴上的刻度标签
    formatter = ticker.ScalarFormatter()
    formatter.set_scientific(False)
    plt.gca().xaxis.set_major_formatter(formatter)
    plt.gca().yaxis.set_major_formatter(formatter)
    plt.grid(True, which='both', linestyle='--', linewidth=0.7, alpha=0.7)
    plt.minorticks_on()
    plt.tight_layout()

    # 显示图形
    fig.savefig(run_dir / "speed_comparison.png")
    plt.close(fig)
    return None


def main():
    parser = argparse.ArgumentParser(description="Plot a saved speed benchmark.")
    parser.add_argument("--run", type=Path, help="Run directory. Defaults to the latest completed run.")
    args = parser.parse_args()

    results_root = Path("results")
    run_dir = args.run
    if run_dir is None:
        completed = [marker.parent for marker in results_root.glob("????-??-??/*/COMPLETE")]
        run_dir = max(completed, default=results_root)

    config_path = run_dir / "config_speed.yaml"
    if not config_path.is_file():
        config_path = Path("config_speed.yaml")
    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    visualise_results(x_axis=config["TEST_DIMENSION"], run_dir=run_dir)
    print(f"Summary and plot saved in {run_dir}")


if __name__ == '__main__':
    main()
