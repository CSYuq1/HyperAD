import numpy as np
from collections import deque
from scipy.spatial import distance
from utils.simulation_core import Detector


class RXBaseline(Detector):
    """
    动态逐行检测异常的 RX 基线实现。
    用于与其他检测方法比较性能。
    实现发表于以下论文：
    Garske, Samuel and Evans, Bradley and Artlett, Christopher and Wong, KC, 2024.
    ERX - a Fast Real-Time Anomaly Detection Algorithm for Hyperspectral Line-Scanning
    arXiv 预印本 arXiv:2408.14947
    """
    def __init__(self,
                 n_bands: int,
                 n_pixels: int,
                 buffer_len: int,
                 pixel_dropout: float = None,
                 bands_dropout: float = None,
                 line_offset: int = 0,
                 normalise_md: bool = False):
        """
        :param n_bands: 高光谱波段数（通道数）。
        :param n_pixels: 每条扫描线的像素数。
        :param buffer_len: 滚动缓冲区最多可存放的扫描线数。
        :param pixel_dropout: 要丢弃的像素比例。
        :param bands_dropout: 要丢弃的波段比例。
        :param line_offset: 当前输入行与输出结果所对应的扫描线之间的行数差。
                例如 line_offset = 1 时，输出最近采集的倒数第二行的结果。
        :param normalise_md: 是否按行标准化马氏距离。
        """

        # 将输入参数保存为实例属性
        self.n_bands = n_bands
        self.n_pixels = n_pixels
        self.buffer_len = buffer_len
        self.line_offset = line_offset
        self.pixel_dropout = pixel_dropout
        self.bands_dropout = bands_dropout
        self.normalise_md = normalise_md

        # 创建缓冲区和扫描线计数器
        self.line_count = 0
        self.buffer = deque(maxlen=buffer_len)

    def forward(self, x):
        # 将新扫描线加入缓冲区
        self.buffer.append(x)
        self.line_count += 1

        # 检查缓冲区是否已填满
        if self.line_count >= self.buffer_len:
            # 将缓冲区中的扫描线合并为像素数组
            pixel_array = np.array(self.buffer).reshape(-1, self.n_bands)

            # 按设置从数组中丢弃部分像素
            if self.pixel_dropout:
                indices = np.random.choice(np.arange(len(pixel_array)),
                                           size=int((1 - self.pixel_dropout) * len(pixel_array)),
                                           replace=False)
                pixel_array = pixel_array[indices]

            # 按设置从数组中丢弃部分波段
            if self.bands_dropout:
                bands = np.random.choice(np.arange(self.n_bands),
                                         size=int((1 - self.bands_dropout) * self.n_bands),
                                         replace=False)
                pixel_array = pixel_array[:, bands]

            # 用保留的像素与波段计算均值和协方差
            mean = pixel_array.mean(axis=0)
            cov = np.cov(pixel_array, rowvar=False)
            inv_cov = np.linalg.inv(cov)

            # 计算马氏距离
            md = distance.cdist(self.buffer[-self.line_offset - 1],
                                mean.reshape(1, -1),
                                metric='mahalanobis',
                                VI=inv_cov).flatten()

            # 启用标准化时，使用本行马氏距离的均值和标准差对其标准化
            if self.normalise_md:
                md = (md - md.mean()) / md.std()
            return md

            # 尚未达到开始检测的行数时返回 None
        else:
            return None

    def reset(self):
        self.line_count = 0
        self.buffer = deque(maxlen=self.buffer_len)
