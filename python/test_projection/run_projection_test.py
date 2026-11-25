from utils.data_paths import resolve_data_path
import os
import yaml
import pickle
import numpy as np
from tqdm import tqdm
from utils.simulation_core import Sampler, DetectionSimulator
from detectors import erx_ablation


#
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
    for n_projdims in tqdm(config["DIMENSION_LIST"], disable=True):
        # 打印当前正在评估的检测器
        print(f"ERX being evaluated when projecting the bands to {n_projdims} dimensions.")

        # 配置 ERX 检测器
        erx_detector = erx_ablation.ERXwAblation(n_bands=n_bands,
                                                 n_pixels=n_pixels,
                                                 buffer_len=config["BUFFER_LEN"],
                                                 n_projdims=n_projdims,
                                                 momentum=config["MOMENTUM"],
                                                 line_offset=config["LINE_OFFSET"],
                                                 normalise_md=config["NORMALISE_MD"])

        # 按配置重复运行实验
        results_dict = {}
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

        # 保存当前投影维数下的处理耗时和马氏距离图
        results_dict["n_projdims"] = n_projdims
        results_dict["times"] = processing_time_list
        results_dict["md_maps"] = detection_results_list

        # 保存检测结果
        # 如果结果目录不存在，则创建它
        if os.path.exists("results") is False:
            os.makedirs("results")

        # 每完成一个算法就保存结果，避免后续出错时丢失已完成的数据
        filename = f"results/projection_results_{n_projdims}"
        with open(fr"{filename}.pkl", 'wb') as f:
            pickle.dump(results_dict, f)
        del results_dict


def get_speed_results(config: dict):
    """
    :param config: 从配置文件读取的实验参数字典。
    :return:
    """
    #
    n_pixels = config["N_PIXELS"]
    n_lines = config["N_LINES"]
    n_bands = config["N_BANDS"]

    # 根据当前像素数、扫描线数和波段数生成模拟数据及逐行采样器
    line_sampler = Sampler(array=(np.random.rand(n_pixels, n_lines, n_bands) * 10000).astype(int), axis=1)

    # 遍历所有待测投影维数
    idx = 0
    speed_dict = {}
    for n_projdims in tqdm(config["SPEED_DIMENSION_LIST"], disable=True):
        # 打印当前正在评估的检测器
        print(f"ERX being evaluated when projecting the bands to {n_projdims} dimensions.")

        # 配置 ERX 检测器
        erx_detector = erx_ablation.ERXwAblation(n_bands=n_bands,
                                                 n_pixels=n_pixels,
                                                 buffer_len=config["BUFFER_LEN"],
                                                 n_projdims=n_projdims,
                                                 momentum=config["MOMENTUM"],
                                                 line_offset=config["LINE_OFFSET"],
                                                 normalise_md=config["NORMALISE_MD"])

        # 按配置重复运行实验
        processing_time_list = []
        n_repeats = config["N_REPEATS"]
        for i in range(n_repeats):
            # 创建仿真器并运行仿真
            sim = DetectionSimulator(sampler=line_sampler,
                                     detector=erx_detector)
            _, seconds_per_line = sim.run(disable_progress_bar=False, save_results=False)

            # 收集每次实验的处理耗时
            processing_time_list.append(seconds_per_line)

        # 保存当前检测器的处理耗时
        speed_dict[n_projdims] = processing_time_list
        print(f"Average processing speed: {1 / np.mean(processing_time_list)} lps.")

    # 如果结果目录不存在，则创建它
    if os.path.exists("results") is False:
        os.makedirs("results")

    # 每完成一种参数组合就保存结果，避免后续出错时丢失数据
    filename = f"results/speed_results_{n_bands}bands"
    with open(fr"{filename}.pkl", 'wb') as f:
        pickle.dump(speed_dict, f)
    idx += 1


def main():
    # 从当前目录读取实验配置
    with open("config_projection.yaml", "r") as config_file:
        config = yaml.safe_load(config_file)

    # 运行实验并保存数值结果
    get_accuracy_results(config=config)
    if config["RUN_SPEED_TEST"]:
        get_speed_results(config=config)
    return None


if __name__ == '__main__':
    main()
