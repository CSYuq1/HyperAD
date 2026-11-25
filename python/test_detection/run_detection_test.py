from utils.data_paths import resolve_data_path
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import yaml
import pickle
import numpy as np
from tqdm import tqdm
from utils.simulation_core import Sampler, DetectionSimulator
from detectors import rx_baseline, rt_ck_rxd, rx_bil, cdlss_ad, lbl_ad, erx


def get_accuracy_results(config: dict, *, results_root=Path("results")):
    """
    :param config: 实验配置字典。
    :return: 本次实验的结果目录。
    """
    started_at = datetime.now().astimezone()
    # 从文件加载高光谱图像
    hsi_dir = config["HSI_DIR"]
    hsi_array = np.load(resolve_data_path(hsi_dir))
    n_pixels, n_lines, n_bands = hsi_array.shape

    # 从图像数组构造逐行采样器，模拟线扫相机
    line_sampler = Sampler(array=hsi_array, axis=1, reverse=config["REVERSE"])
    line_sampler.reset()

    # 创建检测器并存入字典
    detector_dict = {}
    if config["rx_baseline"]["include"]:
        rx_baseline_detector = rx_baseline.RXBaseline(n_bands=n_bands,
                                                      n_pixels=n_pixels,
                                                      buffer_len=config["rx_baseline"]["buffer_len"],
                                                      line_offset=config["rx_baseline"]["buffer_len"]//2,
                                                      normalise_md=config["rx_baseline"]["normalise_md"])
        detector_dict["rx_baseline"] = rx_baseline_detector

    if config["rt_ck_rxd"]["include"]:
        rt_ck_rxd_detector = rt_ck_rxd.RT_CK_RXD(n_bands=n_bands,
                                                 n_pixels=n_pixels,
                                                 buffer_len=config["rt_ck_rxd"]["buffer_len"],
                                                 normalise_md=config["rt_ck_rxd"]["normalise_md"])
        detector_dict["rt_ck_rxd"] = rt_ck_rxd_detector

    if config["rx_bil"]["include"]:
        rx_bil_detector = rx_bil.RX_BIL(n_bands=n_bands,
                                        n_pixels=n_pixels,
                                        buffer_len=config["rx_bil"]["buffer_len"],
                                        pixel_dropout=config["rx_bil"]["pixel_dropout"],
                                        normalise_md=config["rx_bil"]["normalise_md"])
        detector_dict["rx_bil"] = rx_bil_detector

    if config["cdlss_ad"]["include"]:
        cdlss_ad_detector = cdlss_ad.CDLSS_AD(n_bands=n_bands,
                                              n_pixels=n_pixels,
                                              buffer_len=config["cdlss_ad"]["buffer_len"],
                                              normalise_md=config["cdlss_ad"]["normalise_md"])
        detector_dict["cdlss_ad"] = cdlss_ad_detector

    if config["lbl_ad"]["include"]:
        lbl_ad_detector = lbl_ad.LblAD(n_bands=n_bands,
                                       n_pixels=n_pixels,
                                       buffer_len=config["lbl_ad"]["buffer_len"],
                                       pca_dims=config["lbl_ad"]["pca_dims"],
                                       normalise_md=config["lbl_ad"]["normalise_md"])
        detector_dict["lbl_ad"] = lbl_ad_detector

    if config["erx"]["include"]:
        erx_detector = erx.ERX(n_bands=n_bands,
                               n_pixels=n_pixels,
                               n_projdims=config["erx"]["projected_dimensions"],
                               buffer_len=config["erx"]["buffer_len"],
                               momentum=config["erx"]["momentum"],
                               normalise_md=config["erx"]["normalise_md"])
        detector_dict["erx"] = erx_detector

    run_dir = Path(results_root) / started_at.strftime("%Y-%m-%d/%H%M%S.%f")
    run_dir.mkdir(parents=True)
    (run_dir / "config_detection.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    repo_dir = Path(__file__).resolve().parents[1]
    git = {}
    for key, args in (("commit", ["rev-parse", "HEAD"]), ("dirty", ["status", "--porcelain"])):
        try:
            value = subprocess.check_output(
                ["git", *args], cwd=repo_dir, text=True, stderr=subprocess.DEVNULL
            ).strip()
            git[key] = bool(value) if key == "dirty" else value
        except (OSError, subprocess.CalledProcessError):
            git[key] = None
    metadata = {
        "run_id": f"{run_dir.parent.name}/{run_dir.name}",
        "started_at": started_at.isoformat(),
        "command": sys.argv,
        "git": git,
        "random_seed": None,
        "detectors": list(detector_dict),
    }
    (run_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Results directory: {run_dir}")

    # 依次评估各检测器
    for name, detector in tqdm(detector_dict.items(), disable=True):
        # 打印当前正在评估的检测器
        print(f"{name} being evaluated.")

        # 按配置重复运行实验
        processing_time_list = []
        detection_results_list = []
        n_repeats = config["N_REPEATS"]
        for i in range(n_repeats):
            # 创建仿真器并运行仿真
            sim = DetectionSimulator(sampler=line_sampler,
                                     detector=detector)
            md_map, seconds_per_line = sim.run(disable_progress_bar=False)

            # 收集每次实验的处理耗时
            processing_time_list.append(seconds_per_line)
            detection_results_list.append(md_map)

        # 保存当前检测器的处理耗时和马氏距离图
        results_dict = {"times": processing_time_list, "md_maps": detection_results_list}

        # 每完成一个算法就保存结果，避免后续出错时丢失已完成的数据
        result_path = run_dir / f"detection_results_{name}.pkl"
        pending = result_path.with_suffix(".pkl.tmp")
        with pending.open("wb") as f:
            pickle.dump(results_dict, f)
        pending.replace(result_path)

    (run_dir / "COMPLETE").touch()
    return run_dir


def main():
    # 从当前目录读取实验配置
    with open("config_detection.yaml", "r") as config_file:
        config = yaml.safe_load(config_file)

    # 运行实验并保存数值结果
    get_accuracy_results(config=config)
    return None


if __name__ == '__main__':
    main()
