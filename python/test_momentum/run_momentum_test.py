from utils.data_paths import resolve_data_path
import os
import yaml
import pickle
import numpy as np
from tqdm import tqdm
from utils.simulation_core import Sampler, DetectionSimulator
from detectors import erx_ablation


def get_accuracy_results(config: dict):
    """
    :param config: 实验配置字典。
    :return:
    """
    # 从文件加载高光谱图像
    hsi_dir = config["HSI_DIR"]
    hsi_array = np.load(resolve_data_path(hsi_dir))
    n_pixels, n_lines, n_bands = hsi_array.shape

    # 从图像数组构造逐行采样器，模拟线扫相机
    line_sampler = Sampler(array=hsi_array, axis=1, reverse=config["REVERSE"])
    line_sampler.reset()

    # 依次评估各检测器
    results_dict = {}
    for momentum in tqdm(config["MOMENTUM_LIST"], disable=True):
        # 打印当前正在评估的检测器
        print(f"ERX being evaluated with a momentum of: {momentum}")

        # 配置 ERX 检测器
        erx_detector = erx_ablation.ERXwAblation(n_bands=n_bands,
                                                 n_pixels=n_pixels,
                                                 buffer_len=config["BUFFER_LEN"],
                                                 n_projdims=config["PROJECTED_DIMENSIONS"],
                                                 momentum=momentum,
                                                 line_offset=config["LINE_OFFSET"],
                                                 normalise_md=config["NORMALISE_MD"])

        # 按配置重复运行实验
        processing_time_list = []
        detection_results_list = []
        n_repeats = config["N_REPEATS"]
        for i in range(n_repeats):
            # 创建仿真器并运行仿真
            sim = DetectionSimulator(sampler=line_sampler,
                                     detector=erx_detector)
            md_map, seconds_per_line = sim.run(disable_progress_bar=False)

            # 收集每次实验的处理耗时
            processing_time_list.append(seconds_per_line)
            detection_results_list.append(md_map)

        # 保存当前检测器的处理耗时和马氏距离图
        results_dict["momentum"] = momentum
        results_dict["times"] = processing_time_list
        results_dict["md_maps"] = detection_results_list

        # 保存检测结果
        # 如果结果目录不存在，则创建它
        if os.path.exists("results") is False:
            os.makedirs("results")

        # 每完成一个算法就保存结果，避免后续出错时丢失已完成的数据
        filename = f"results/momentum_results_{momentum}"
        with open(fr"{filename}.pkl", 'wb') as f:
            pickle.dump(results_dict, f)


def main():
    # 从当前目录读取实验配置
    with open("config_momentum.yaml", "r") as config_file:
        config = yaml.safe_load(config_file)

    # 运行实验并保存数值结果
    get_accuracy_results(config=config)
    return None


if __name__ == '__main__':
    main()
