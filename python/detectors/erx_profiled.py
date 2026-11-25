from time import perf_counter_ns

import numpy as np
from sklearn.utils.extmath import safe_sparse_dot
from sklearn.utils.validation import check_is_fitted, validate_data

from detectors.erx import ERX


class ProfiledERX(ERX):
    """复用 ERX 的初始化和重置逻辑，为测速记录逐行阶段耗时。"""

    # 接收一条扫描线，输出异常检测结果
    def forward_profiled(self, x, *, stage_times):
        """
        :param x: 一条高光谱扫描线，形状为 (n_pixels, n_bands)。
        :param stage_times: 空字典，用于记录本行各执行阶段的耗时（纳秒）。
        :return: 形状为 (n_pixels,) 的马氏距离数组，可选按行标准化。预热时返回 None。
        """
        # 按 sklearn transform 的计算顺序单独测量输入校验和矩阵乘法。
        projector = self.random_projector
        z = x
        if projector is not None:
            start = perf_counter_ns()
            check_is_fitted(projector)
            x = validate_data(projector, x, reset=False, dtype=[np.float64, np.float32])
            stage_times["projection_validation_ns"] = perf_counter_ns() - start
            start = perf_counter_ns()
            z = safe_sparse_dot(x, projector.components_.T, dense_output=projector.dense_output)
            stage_times["projection_matmul_ns"] = perf_counter_ns() - start
        start = perf_counter_ns()

        # 计算当前行的均值和协方差
        line_mean = z.mean(axis=0)
        end = perf_counter_ns()
        stage_times["line_mean_ns"] = end - start
        start = perf_counter_ns()
        line_cov = np.cov(z, rowvar=False) + self.I_small
        end = perf_counter_ns()
        stage_times["line_covariance_ns"] = end - start
        start = perf_counter_ns()

        # 更新背景统计量
        if self.line_count == 0:
            # 用首行的统计量初始化背景
            self.mean = line_mean
            self.cov = line_cov
        else:
            # 指数移动更新统计量
            self.mean -= (self.mean - line_mean) * self.momentum
            self.cov -= (self.cov - line_cov) * self.momentum

        self.line_count += 1
        stage_times["background_update_ns"] = perf_counter_ns() - start

        # 检查是否达到开始检测的行数
        if self.line_count >= self.buffer_len:
            # 使用 Cholesky 分解计算马氏距离
            start = perf_counter_ns()
            delta = z - self.mean
            stage_times["center_ns"] = perf_counter_ns() - start
            md = _profiled_mahalanobis(delta, self.cov, self.I_small, stage_times=stage_times)

            # 启用标准化时，使用本行马氏距离的均值和标准差对其标准化
            if self.normalise_md:
                start = perf_counter_ns()
                md = (md - md.mean()) / md.std()
                stage_times["normalization_ns"] = perf_counter_ns() - start
            return md

        # 尚未达到开始检测的行数时返回 None
        return None


def _profiled_mahalanobis(delta, cov, I_small, *, stage_times):
    # 对矩阵进行 Cholesky 分解，得到下三角因子
    start = perf_counter_ns()
    L = np.linalg.cholesky(cov + I_small)
    stage_times["cholesky_ns"] = perf_counter_ns() - start
    start = perf_counter_ns()

    # 通过前向代入求解三角方程，再取范数得到马氏距离
    Z = np.linalg.solve(L, delta.T)
    stage_times["solve_ns"] = perf_counter_ns() - start
    start = perf_counter_ns()
    md = np.linalg.norm(Z, axis=0)
    stage_times["distance_norm_ns"] = perf_counter_ns() - start
    return md
