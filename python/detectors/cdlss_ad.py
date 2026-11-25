import numpy as np
from collections import deque
from utils.simulation_core import Detector


class CDLSS_AD(Detector):
    """
    实现依据以下论文：
    Zhang, L., Peng, B., Zhang, F., Wang, L., Zhang, H., Zhang, P. and Tong, Q., 2017.
    Fast real-time causal linewise progressive hyperspectral anomaly detection via cholesky decomposition.
    IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 10(10), pp.4614-4629.
    """
    def __init__(self,
                 n_bands: int,
                 n_pixels: int,
                 buffer_len: int,
                 line_offset: int = 0,
                 normalise_md: bool = False):
        """
        :param n_bands: 高光谱波段数（通道数）。
        :param n_pixels: 每条扫描线的像素数。
        :param buffer_len: 滚动缓冲区最多可存放的扫描线数。
        :param line_offset: 当前输入行与输出结果所对应的扫描线之间的行数差。
                例如 line_offset = 1 时，输出最近采集的倒数第二行的结果。
        :param normalise_md: 是否按行标准化马氏距离。
        """

        # 将输入参数保存为实例属性
        self.n_bands = n_bands
        self.n_pixels = n_pixels
        self.buffer_len = buffer_len
        self.line_offset = line_offset
        self.normalise_md = normalise_md

        # 创建缓冲区，分别存放原始扫描线和自相关矩阵
        self.buffer = deque(maxlen=buffer_len)
        self.corr_buffer = deque(maxlen=buffer_len)

        # 初始化随输入更新的状态变量
        self.line_count = 0
        self.corr = np.zeros((n_bands, n_bands))
        self.mini_I = np.identity(n_bands) * 1e-6

    # forward 接收一条扫描线并输出异常检测结果
    def forward(self, x):
        # 将当前扫描线加入缓冲区
        self.line_count += 1
        self.buffer.append(x)

        # 计算当前行的自相关矩阵
        line_corr = (x.T @ x) / self.n_pixels

        # 检查缓冲区是否尚未填满
        if self.line_count < self.buffer_len:
            # 将当前行的相关矩阵存入缓冲区
            self.corr_buffer.append(line_corr)

            # 更新自相关矩阵
            a = (self.line_count - 1) / self.line_count
            b = 1 / self.line_count
            self.corr = a * self.corr + b * line_corr

            # 缓冲区尚未填满，返回 None
            return None

        else:
            # 使用此前的相关矩阵计算当前行的马氏距离
            md = mahalanobis_cholesky(delta=self.buffer[-self.line_offset - 1],
                                      cov=self.corr,
                                      I_mini=self.mini_I)

            # 启用标准化时，使用本行马氏距离的均值和标准差对其标准化
            if self.normalise_md:
                md = (md - md.mean()) / md.std()

            # 更新自相关矩阵并返回检测结果
            old_corr = self.corr_buffer[0]
            self.corr_buffer.append(line_corr)
            self.corr += (1 / self.buffer_len) * (line_corr - old_corr)
            return md

    # 重置检测器
    def reset(self):
        self.line_count = 0
        self.buffer = deque(maxlen=self.buffer_len)
        self.corr_buffer = deque(maxlen=self.buffer_len)
        self.corr = np.zeros((self.n_bands, self.n_bands))


def mahalanobis_cholesky(delta, cov, I_mini):
    # 对矩阵进行 Cholesky 分解，得到下三角因子
    L = np.linalg.cholesky(cov + I_mini)

    # 通过前向代入求解三角方程，再取范数得到马氏距离
    Z = np.linalg.solve(L, delta.T)
    return np.linalg.norm(Z, axis=0)
