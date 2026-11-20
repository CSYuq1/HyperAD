import os
import yaml
import pickle
import itertools
import numpy as np
from tqdm import tqdm
from utils.simulation_core import Sampler, DetectionSimulator
from detectors import rx_baseline, rt_ck_rxd, rx_bil, cdlss_ad, lbl_ad, erx


def get_speed_results(config: dict):
    """
    :param config: 从配置文件读取的实验参数字典。
    :return:
    """

    # 遍历数据尺寸参数的所有组合
    idx = 0
    for n_pixels, n_lines, n_bands in itertools.product(config["N_PIXELS"], config["N_LINES"], config["N_BANDS"]):
        # 保存当前数据尺寸参数
        params_dict = {"n_pixels": n_pixels,
                       "n_lines": n_lines,
                       "n_bands": n_bands}

        # 根据当前像素数、扫描线数和波段数生成模拟数据及逐行采样器
        line_sampler = Sampler(array=(np.random.rand(n_pixels, n_lines, n_bands) * 10000).astype(int),
                               axis=1)
        line_sampler.reset()

        # 创建检测器并存入字典
        detector_dict = {}

        # 配置 RX 基线检测器
        if config["rx_baseline"]["include"]:
            rx_baseline_detector = rx_baseline.RXBaseline(n_bands=n_bands,
                                                          n_pixels=n_pixels,
                                                          buffer_len=config["rx_baseline"]["buffer_len"],
                                                          line_offset=config["rx_baseline"]["buffer_len"] // 2,
                                                          normalise_md=config["rx_baseline"]["normalise_md"])
            detector_dict["rx_baseline"] = rx_baseline_detector

        # 配置 RT-CK-RXD 检测器
        if config["rt_ck_rxd"]["include"]:
            rt_ck_rxd_detector = rt_ck_rxd.RT_CK_RXD(n_bands=n_bands,
                                                     n_pixels=n_pixels,
                                                     buffer_len=config["rt_ck_rxd"]["buffer_len"],
                                                     normalise_md=config["rt_ck_rxd"]["normalise_md"])
            detector_dict["rt_ck_rxd"] = rt_ck_rxd_detector

        # 配置 RX-BIL 检测器
        if config["rx_bil"]["include"]:
            rx_bil_detector = rx_bil.RX_BIL(n_bands=n_bands,
                                            n_pixels=n_pixels,
                                            buffer_len=config["rx_bil"]["buffer_len"],
                                            pixel_dropout=config["rx_bil"]["pixel_dropout"],
                                            normalise_md=config["rx_bil"]["normalise_md"])
            detector_dict["rx_bil"] = rx_bil_detector

        # 配置 CDLSS-AD 检测器
        if config["cdlss_ad"]["include"]:
            cdlss_ad_detector = cdlss_ad.CDLSS_AD(n_bands=n_bands,
                                                  n_pixels=n_pixels,
                                                  buffer_len=config["cdlss_ad"]["buffer_len"],
                                                  normalise_md=config["cdlss_ad"]["normalise_md"])
            detector_dict["cdlss_ad"] = cdlss_ad_detector

        # 配置 LBL-AD 检测器
        if config["lbl_ad"]["include"]:
            lbl_ad_detector = lbl_ad.LblAD(n_bands=n_bands,
                                           n_pixels=n_pixels,
                                           buffer_len=config["lbl_ad"]["buffer_len"],
                                           pca_dims=config["lbl_ad"]["pca_dims"],
                                           normalise_md=config["lbl_ad"]["normalise_md"])
            detector_dict["lbl_ad"] = lbl_ad_detector

        # 配置 ERX 检测器
        if config["erx"]["include"]:
            erx_detector = erx.ERX(n_bands=n_bands,
                                   n_pixels=n_pixels,
                                   buffer_len=config["erx"]["buffer_len"],
                                   n_projdims=config["erx"]["projected_dimensions"],
                                   momentum=config["erx"]["momentum"],
                                   normalise_md=config["erx"]["normalise_md"])
            detector_dict["erx"] = erx_detector

        # 依次评估各检测器
        speed_dict = {}
        print(f"Detectors being evaluated for {n_pixels} pixels, {n_lines} lines, and {n_bands} bands.")
        for model_name, detector in tqdm(detector_dict.items(), disable=True):
            # 按配置重复运行实验
            processing_time_list = []
            n_repeats = config["N_REPEATS"]
            print(f"Evaluating {model_name}...")
            for i in range(n_repeats):
                # 创建仿真器并运行仿真
                sim = DetectionSimulator(sampler=line_sampler,
                                         detector=detector)
                _, seconds_per_line = sim.run(disable_progress_bar=False, save_results=False)

                # 收集每次实验的处理耗时
                processing_time_list.append(seconds_per_line)

            # 保存当前检测器的处理耗时
            speed_dict[model_name] = processing_time_list
            print(f"Average processing speed: {1 / np.mean(processing_time_list)} lps.")

        # 将数据尺寸参数写入结果，以便区分各组测速结果
        results_dict = {"params": params_dict,
                        "time": speed_dict}

        # 如果结果目录不存在，则创建它
        if os.path.exists("results") is False:
            os.makedirs("results")

        # 每完成一种参数组合就保存结果，避免后续出错时丢失数据
        filename = f"results/results_{n_pixels}pixels_{n_lines}lines_{n_bands}bands"
        with open(fr"{filename}.pkl", 'wb') as f:
            pickle.dump(results_dict, f)
        idx += 1


def main():
    # 从当前目录读取实验配置
    with open("config_speed.yaml", "r") as config_file:
        config = yaml.safe_load(config_file)

    # 运行实验并保存数值结果
    get_speed_results(config=config)
    return None


if __name__ == '__main__':
    main()
