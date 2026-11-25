import numpy as np
from numba import njit
from collections import deque
from scipy.spatial import distance
from utils.simulation_core import Detector
from threadpoolctl import threadpool_limits


class RT_CK_RXD(Detector):
    """
    实现依据以下论文：
    Chen, S.Y., Wang, Y., Wu, C.C., Liu, C. and Chang, C.I., 2014.
    Real-time causal processing of anomaly detection for hyperspectral imagery.
    IEEE transactions on aerospace and electronic systems, 50(2), pp.1511-1534.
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

        # 保存参数
        self.n_bands = n_bands
        self.n_pixels = n_pixels
        self.buffer_len = buffer_len
        self.line_offset = line_offset
        self.normalise_md = normalise_md

        # 创建缓冲区
        self.buffer = deque(maxlen=buffer_len)

        # 初始化随输入更新的状态变量
        self.line_count = 0
        self.pixel_count = 0
        self.mean = np.zeros(n_bands)
        self.inv_cov = np.identity(n_bands)

    # forward 接收一条扫描线并输出异常检测结果
    def forward(self, x):
        # 将当前扫描线加入缓冲区
        self.line_count += 1
        self.buffer.append(x)

        # 检查缓冲区是否首次填满
        if self.line_count == self.buffer_len:
            # 将缓冲区中的扫描线合并为像素数组
            pixel_array = np.array(self.buffer).reshape(-1, self.n_bands)

            # 更新已处理的像素总数
            self.pixel_count += len(pixel_array)

            # 计算所有像素的均值和协方差
            self.mean = pixel_array.mean(axis=0)
            cov = np.cov(pixel_array, rowvar=False)
            self.inv_cov = np.linalg.inv(cov)

            # 计算马氏距离
            md = distance.cdist(self.buffer[-self.line_offset - 1],
                                self.mean.reshape(1, -1),
                                metric='mahalanobis',
                                VI=self.inv_cov).flatten()

            # 启用标准化时，使用本行马氏距离的均值和标准差对其标准化
            if self.normalise_md:
                md = (md - md.mean()) / md.std()
            return md

        # 判断缓冲区是否已进入滚动更新阶段
        elif self.line_count > self.buffer_len:
            # 逐个处理像素并更新逆协方差矩阵
            md = []
            y = self.buffer[-self.line_offset - 1]
            for i in range(len(x)):
                # 更新已处理的像素总数
                self.pixel_count += 1

                # 取出当前像素
                x_i = x[i]
                y_i = y[i]

                # 递推更新均值
                self.mean += (x_i - self.mean) / self.pixel_count

                # 使用 Woodbury 公式更新逆协方差矩阵
                self.inv_cov = inv_cov_update_pixel(inv_cov=self.inv_cov,
                                                    x_i=x_i,
                                                    mean=self.mean,
                                                    n_pixels=self.pixel_count)

                # 将当前像素的马氏距离加入列表
                md_i = distance.mahalanobis(u=y_i,
                                            v=self.mean,
                                            VI=self.inv_cov)
                md.append(md_i)

            # 将列表转换为数组
            md = np.array(md)

            # 启用标准化时，使用本行马氏距离的均值和标准差对其标准化
            if self.normalise_md:
                md = (md - md.mean()) / md.std()
            return md

        # 尚未达到开始检测的行数时返回 None
        else:
            return None

    # 重置检测器
    def reset(self):
        self.line_count = 0
        self.pixel_count = 0
        self.mean = np.zeros(self.n_bands)
        self.inv_cov = np.identity(self.n_bands)
        self.buffer = deque(maxlen=self.buffer_len)


@njit
def inv_cov_update_pixel(inv_cov: np.ndarray,
                         x_i: np.ndarray,
                         mean: np.ndarray,
                         n_pixels: int):
    """
    :param inv_cov: 更新前的逆协方差矩阵。
    :param x_i: 当前像素的高光谱向量。
    :param mean: 像素光谱均值向量。
    :param n_pixels: 截至当前已处理的像素总数。
    :return:
    """
    # 定义临时变量以简化计算
    z = np.expand_dims(x_i - mean, axis=1)
    A_inv = (n_pixels / (n_pixels - 1)) * inv_cov
    u = (1 / np.sqrt(n_pixels)) * z
    v_t = u.T
    a = v_t.dot(A_inv)

    # 计算更新后的逆协方差矩阵
    new_inv_cov = A_inv - ((A_inv.dot(u) @ a) / (1 + a.dot(u)))
    return new_inv_cov


@threadpool_limits.wrap(limits=1, user_api='blas')
def calc_mahalanobis_distance(x, mean, inv_cov):
    diff = x - mean
    mahalanobis_dist = np.sqrt(np.dot(np.dot(diff, inv_cov), diff.T))
    return mahalanobis_dist
