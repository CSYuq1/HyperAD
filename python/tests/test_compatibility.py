"""用小规模合成数据检查新版 Python 和科学计算库的兼容性。"""

import importlib.util
from contextlib import chdir
from pathlib import Path
import pickle
import runpy
import tempfile
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_curve

from detectors.cdlss_ad import CDLSS_AD
from detectors.erx import ERX, mahalanobis_cholesky
from detectors.erx_ablation import ERXwAblation, ERX_R
from detectors.lbl_ad import LblAD
from detectors.rt_ck_rxd import RT_CK_RXD, inv_cov_update_pixel
from detectors.rx_baseline import RXBaseline
from detectors.rx_bil import RX_BIL
from utils.metrics import calc_auc_dt, calc_auc_ft
from utils.simulation_core import DetectionSimulator, Sampler


class EnvironmentCompatibilityTests(unittest.TestCase):
    def test_all_detectors_process_and_reset(self):
        np.random.seed(42)
        rng = np.random.default_rng(42)
        # 采用与原始速度实验相同数量级的合成输入。
        data = rng.uniform(0, 10000, size=(32, 12, 8))
        shared = dict(n_pixels=32, n_bands=8, buffer_len=4)
        detectors = [
            ERX(**shared, n_projdims=3),
            ERXwAblation(**shared, n_projdims=3),
            ERXwAblation(**shared, n_projdims=None, momentum=None),
            ERX_R(**shared),
            RXBaseline(**shared),
            RX_BIL(**shared, pixel_dropout=0.5),
            RT_CK_RXD(**shared),
            LblAD(**shared, pca_dims=2),
            CDLSS_AD(**shared),
        ]
        for detector in detectors:
            with self.subTest(detector=type(detector).__name__):
                simulator = DetectionSimulator(Sampler(data, axis=1), detector)
                for _ in range(2):
                    result, seconds_per_line = simulator.run(disable_progress_bar=True)
                    self.assertEqual(result.shape, (32, 12))
                    self.assertTrue(np.isfinite(result).all())
                    self.assertGreater(seconds_per_line, 0)
                    self.assertTrue(np.any(result[:, 3:] > 0))
        self.assertTrue(inv_cov_update_pixel.nopython_signatures)

    def test_cholesky_matches_mahalanobis_reference(self):
        rng = np.random.default_rng(7)
        matrix = rng.normal(size=(5, 5))
        covariance = matrix @ matrix.T + np.eye(5)
        delta = rng.normal(size=(13, 5))
        regularization = np.eye(5) * 1e-5
        inverse = np.linalg.inv(covariance + regularization)
        expected = np.sqrt(np.einsum("ij,jk,ik->i", delta, inverse, delta))
        np.testing.assert_allclose(
            mahalanobis_cholesky(delta, covariance, regularization),
            expected,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_threshold_auc_accepts_modern_roc_sentinel(self):
        fpr, tpr, thresholds = roc_curve([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertTrue(np.isinf(thresholds[0]))
        for rates, function in ((tpr, calc_auc_dt), (fpr, calc_auc_ft)):
            with self.subTest(metric=function.__name__):
                result = function(rates, thresholds)
                self.assertTrue(np.isfinite(result))
                self.assertGreaterEqual(result, 0)
                self.assertLessEqual(result, 1)
                self.assertEqual(result, function(rates[1:], thresholds[1:]))

    def test_threshold_auc_preserves_finite_input_convention(self):
        self.assertAlmostEqual(calc_auc_dt([0, 0.5, 1], [5, 3, 0]), 0.45)
        self.assertEqual(calc_auc_dt([0, 1], [2, 2]), 0.0)
        with self.assertRaises(ValueError):
            calc_auc_dt([0, 1], [3])

    def test_real_time_demo_draws_the_complete_short_stream(self):
        path = Path(__file__).resolve().parents[1] / "1_real_time_example.py"
        spec = importlib.util.spec_from_file_location("real_time_example", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        data = np.random.default_rng(8).normal(size=(32, 103, 8))
        try:
            with patch.object(module.np, "load", return_value=data), patch.object(plt, "show"):
                module.real_time_demo(data_path="synthetic.npy")
            image = plt.gcf().axes[0].images[0]
            self.assertEqual(image.get_array().shape, (32, 103))
            self.assertTrue(np.isfinite(image.get_clim()).all())
        finally:
            plt.close("all")

    def test_threshold_search_runs_and_aggregates(self):
        np.random.seed(42)
        root = Path(__file__).resolve().parents[1]
        folder = root / "threshold_gridsearch"
        run = runpy.run_path(str(folder / "run_threshold_test.py"))
        show = runpy.run_path(str(folder / "show_threshold_results.py"))
        config = yaml.safe_load((folder / "config_threshold.yaml").read_text())
        config.update(HSI_DIR="hsi.npy", MASK_DIR="mask.npy", N_REPEATS=1,
                      THRESHOLD_LIST=[0.5, 1.5])
        for value in config.values():
            if isinstance(value, dict) and "include" in value:
                value["include"] = False
        config["erx"].update(include=True, buffer_len=4)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            data = np.random.default_rng(42).uniform(0, 10000, size=(32, 12, 8))
            mask = np.zeros((32, 12), dtype=np.uint8)
            mask[10:15, 7:10] = 1
            data[mask.astype(bool)] += 15000
            np.save(workspace / "hsi.npy", data)
            np.save(workspace / "mask.npy", mask)
            (workspace / "experiment").mkdir()
            with chdir(workspace / "experiment"):
                run["get_threshold_results"](config)
                show["visualise_results"](config)
                result = pd.read_csv("results/formatted_results_erx.csv", index_col=0)
                self.assertEqual(len(result), 2)
                self.assertTrue(np.isfinite(result.to_numpy()).all())

    def test_projection_speed_plot_accepts_no_projection(self):
        root = Path(__file__).resolve().parents[1]
        show = runpy.run_path(str(root / "test_projection/show_projection_results.py"))
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            Path("results").mkdir()
            with Path("results/speed_results_8bands.pkl").open("wb") as handle:
                pickle.dump({1: [0.001, 0.002], None: [0.003, 0.004]}, handle)
            try:
                show["visualise_speed_results"]({"N_BANDS": 8})
                self.assertTrue(Path("results/general_speed_comparison.png").is_file())
            finally:
                plt.close("all")


if __name__ == "__main__":
    unittest.main()
