import numpy as np
from collections import deque
from utils.simulation_core import Detector
from sklearn.random_projection import SparseRandomProjection


class ERX(Detector):
    """
    一种快速的 RX 变体，采用指数移动更新均值和协方差。
    实现发表于以下论文：
    Garske, Samuel and Evans, Bradley and Artlett, Christopher and Wong, KC, 2024.
    ERX - a Fast Real-Time Anomaly Detection Algorithm for Hyperspectral Line-Scanning
    arXiv 预印本 arXiv:2408.14947
    """
    def __init__(self,
                 n_bands: int,
                 n_pixels: int,
                 buffer_len: int = 99,
                 n_projdims: int | None = 5,
                 momentum: float = 0.1,
                 normalise_md: bool = False,
                 *,
                 random_state: int | None = None):
        """
        :param n_bands: 相机输出的高光谱波段数（通道数）。
        :param n_pixels: 每条扫描线的像素数，即扫描线宽度。
        :param buffer_len: 处理到第几条扫描线时开始输出分数。
        :param n_projdims: 稀疏随机投影的目标维数。None 表示使用全波段。
        :param momentum: 当前输入行的均值和协方差在更新时所占的权重。
                更新前的均值和协方差所占的权重为 1 - momentum。
        :param normalise_md: 是否按行标准化马氏距离。
        """
        # 将输入参数保存为实例属性
        self.n_bands = n_bands
        self.n_pixels = n_pixels
        self.momentum = momentum
        self.n_projdims = n_projdims
        self.buffer_len = buffer_len
        self.normalise_md = normalise_md
        self.random_state = random_state

        # 初始化随输入更新的状态变量
        self.cov = None
        self.mean = None
        self.line_count = 0

        # 构造乘以小系数的单位矩阵，并创建稀疏随机投影（SRP）对象
        self.I_small = np.identity(n_bands if n_projdims is None else n_projdims) * 1e-5
        self._reset_projection()

    # 接收一条扫描线，输出异常检测结果
    def forward(self, x):
        """
        :param x: 一条高光谱扫描线，形状为 (n_pixels, n_bands)。
        :return: 形状为 (n_pixels,) 的马氏距离数组，可选按行标准化。预热时返回 None。
        """
        # 将像素的高光谱向量投影到更低维
        z = x if self.random_projector is None else self.random_projector.transform(x)

        # 计算当前行的均值和协方差
        line_mean = z.mean(axis=0)
        line_cov = np.cov(z, rowvar=False) + self.I_small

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

        # 检查是否达到开始检测的行数
        if self.line_count >= self.buffer_len:
            # 使用 Cholesky 分解计算马氏距离
            delta = z - self.mean
            md = mahalanobis_cholesky(delta=delta,
                                      cov=self.cov,
                                      I_small=self.I_small)

            # 启用标准化时，使用本行马氏距离的均值和标准差对其标准化
            if self.normalise_md:
                md = (md - md.mean()) / md.std()
            return md

        # 尚未达到开始检测的行数时返回 None
        else:
            return None

    # 重置检测器
    def reset(self):
        """
        清空 ERX 的统计量和行计数，并重新生成稀疏随机投影。
        """
        self.cov = None
        self.mean = None
        self.line_count = 0
        self._reset_projection()

    def _reset_projection(self):
        self.random_projector = None
        if self.n_projdims is None:
            return
        self.random_projector = SparseRandomProjection(
            n_components=self.n_projdims, random_state=self.random_state
        )
        self.random_projector.fit(X=np.ones(shape=(self.n_pixels, self.n_bands)))


def mahalanobis_cholesky(delta, cov, I_small):
    # 对矩阵进行 Cholesky 分解，得到下三角因子
    L = np.linalg.cholesky(cov + I_small)

    # 通过前向代入求解三角方程，再取范数得到马氏距离
    Z = np.linalg.solve(L, delta.T)
    return np.linalg.norm(Z, axis=0)
