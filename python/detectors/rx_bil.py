import numpy as np
from collections import deque
from scipy.spatial import distance
from utils.simulation_core import Detector


class RX_BIL(Detector):
    """
    实现依据以下论文：
    Du, Q. and Nekovei, R., 2009.
    Fast real-time onboard processing of hyperspectral imagery for detection and classification.
    Journal of Real-Time Image Processing, 4(3), pp.273-286.
    """
    def __init__(self,
                 n_bands: int,
                 n_pixels: int,
                 buffer_len: int,
                 pixel_dropout: float = None,
                 line_offset: int = 0,
                 normalise_md: bool = False):
        """
        :param n_bands: 高光谱波段数（通道数）。
        :param n_pixels: 每条扫描线的像素数。
        :param buffer_len: 滚动缓冲区最多可存放的扫描线数。
        :param pixel_dropout: 每条线要丢弃的像素比例。
        :param line_offset: 当前输入行与输出结果所对应的扫描线之间的行数差。
               例如 line_offset = 1 时，输出最近采集的倒数第二行的结果。
        :param normalise_md: 是否按行标准化马氏距离。
        """

        # 保存实例属性
        self.n_bands = n_bands
        self.n_pixels = n_pixels
        self.buffer_len = buffer_len
        self.line_offset = line_offset
        self.pixel_dropout = pixel_dropout
        self.normalise_md = normalise_md

        # 创建缓冲区
        self.buffer = deque(maxlen=buffer_len)

        # 初始化随输入更新的状态变量
        self.line_count = 0
        self.pixel_count = 0
        self.inv_corr = None
        self.n_pixels_dropout = int((1 - pixel_dropout) * n_pixels)
        self.I = np.identity(self.n_pixels_dropout)
        self.zero_mean = np.zeros((1, n_bands))

    def forward(self, x):
        # 将当前扫描线加入缓冲区
        self.line_count += 1
        self.buffer.append(x)

        # 按设置从数组中丢弃部分像素
        if self.pixel_dropout:
            indices = np.random.choice(np.arange(self.n_pixels),
                                       size=self.n_pixels_dropout,
                                       replace=False)
            x = x[indices]

        # 用首行的逆相关矩阵作为初始值
        if self.line_count == 1:
            self.inv_corr = np.linalg.inv(x.T @ x)
        else:
            # 用 Woodbury 公式逐行更新逆相关矩阵
            self.inv_corr = inv_corr_update_line(inv_corr=self.inv_corr,
                                                 x=x,
                                                 I=self.I)

        # 检查缓冲区是否已填满
        if self.line_count >= self.buffer_len:
            # 计算指定扫描线的马氏距离
            md = distance.cdist(self.buffer[-self.line_offset - 1],
                                self.zero_mean,
                                metric='mahalanobis',
                                VI=self.inv_corr).flatten()

            # 启用标准化时，使用本行马氏距离的均值和标准差对其标准化
            if self.normalise_md:
                md = (md - md.mean()) / md.std()
            return md

            # 尚未达到开始检测的行数时返回 None
        else:
            return None

    def reset(self):
        self.inv_corr = None
        self.line_count = 0
        self.pixel_count = 0
        self.buffer = deque(maxlen=self.buffer_len)


def inv_corr_update_line(inv_corr, x, I):
    a = inv_corr @ x.T  # n_bands * n_pixels
    b = np.linalg.inv(I + (x @ a))  # n_pixels * n_pixels
    c = x @ inv_corr  # n_pixels * n_bands
    new_inv_corr = inv_corr - a @ b @ c
    return new_inv_corr


def inv_cov_update_line(inv_cov, x, mean, n):
    # 定义临时变量以简化计算
    Z = (x - mean).T
    A_inv = (n / (n - 1)) * inv_cov
    U = (1 / np.sqrt(n)) * Z
    V_t = U.T

    a = A_inv @ U
    I = np.identity(len(x))
    b = np.linalg.inv(I + (V_t @ a))
    c = V_t @ A_inv

    # 计算更新后的逆协方差矩阵
    new_inv_cov = A_inv - (a @ b @ c)
    return new_inv_cov
