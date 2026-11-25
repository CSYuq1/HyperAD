import numpy as np
from numba import njit
from collections import deque
from scipy.spatial import distance
from utils.simulation_core import Detector


class LblAD(Detector):
    """
    实现依据以下论文：
    Horstrand, P., Díaz, M., Guerra, R., López, S. and López, J.F., 2019.
    A novel hyperspectral anomaly detection algorithm for real-time applications with push-broom sensors.
    IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 12(12), pp.4787-4797.
    """

    def __init__(self,
                 n_bands: int,
                 n_pixels: int,
                 buffer_len: int,
                 pca_dims: int = 3,
                 line_offset: int = 0,
                 normalise_md: bool = False):
        """
        :param n_bands: 高光谱波段数（通道数）。
        :param n_pixels: 每条扫描线的像素数。
        :param buffer_len: 滚动缓冲区最多可存放的扫描线数。
        :param pca_dims: PCA 降维后保留的主成分数。
        :param normalise_md: 是否按行标准化马氏距离。
        """

        # 将输入参数保存为实例属性
        self.n_bands      = n_bands
        self.pca_dims     = pca_dims
        self.n_pixels     = n_pixels
        self.buffer_len   = buffer_len
        self.line_offset  = line_offset
        self.normalise_md = normalise_md

        # 创建缓冲区
        self.buffer = deque(maxlen=buffer_len)

        # 初始化随输入更新的状态变量
        self.md_std = 1
        self.md_mean = 0
        self.line_count = 0
        self.pixel_count = 0
        self.mean = np.zeros(n_bands)
        self.sum_x = np.zeros(n_bands)
        self.zero_mean = np.zeros((1, pca_dims))
        self.cov_prime = np.zeros((n_bands, n_bands))

    def forward(self, x):
        # 将当前扫描线加入缓冲区
        self.line_count += 1
        self.buffer.append(x)

        # 用新扫描线更新状态变量
        self.sum_x += x.sum(axis=0)
        self.pixel_count += self.n_pixels
        self.mean = self.sum_x / self.pixel_count
        cov_update = ((x - self.mean).T @ (x - self.mean))
        cov_prime = self.cov_prime + cov_update

        # 检查缓冲区是否已填满
        if self.line_count >= self.buffer_len:
            # 计算协方差
            cov = cov_prime / self.pixel_count

            # 求协方差矩阵的特征值和特征向量
            rand_vec = np.random.rand(len(cov))
            E_0 = rand_vec / rand_vec.sum()
            e_arr, E_arr = subspace_calculation(cov_prime=cov,
                                                E_0=E_0,
                                                pca_dims=self.pca_dims)

            # 将当前行投影到新的子空间
            Y = E_arr @ (self.buffer[-self.line_offset - 1] - self.mean).T
            cov_transformed = np.diag(e_arr)

            # 计算马氏距离
            md = distance.cdist(Y.T,
                                self.zero_mean,
                                metric='mahalanobis',
                                VI=np.linalg.inv(cov_transformed)).flatten()

            # 只用背景像素更新马氏距离的均值和标准差
            background_mask = np.where(md > self.md_mean + self.md_std * 15, 0, 1)
            n_background = background_mask.sum()

            self.md_mean = (md * background_mask).sum() / n_background
            self.md_std = (((md - self.md_mean) ** 2) * background_mask).sum() / (n_background - 1)

            # 检测到异常时不更新 cov_prime
            if n_background == len(background_mask):
                self.cov_prime = cov_prime

            # 启用标准化时，使用本行马氏距离的均值和标准差对其标准化
            if self.normalise_md:
                md = (md - md.mean()) / md.std()
            return md

        else:
            # 缓冲区尚未填满时更新协方差，并返回 None
            self.cov_prime = cov_prime
            return None

    def reset(self):
        self.buffer = deque(maxlen=self.buffer_len)
        self.md_std = 1
        self.md_mean = 0
        self.line_count = 0
        self.pixel_count = 0
        self.mean = np.zeros(self.n_bands)
        self.sum_x = np.zeros(self.n_bands)
        self.zero_mean = np.zeros((1, self.pca_dims))
        self.cov_prime = np.zeros((self.n_bands, self.n_bands))


def subspace_calculation(cov_prime, E_0, pca_dims, tol=1e-5):
    # 用幂法求初始特征值和特征向量
    e_0, E_0 = power_method(cov_prime, E_0, tol)

    # 初始化状态变量
    i = 2
    B = cov_prime
    e_arr, E_arr = [e_0], [E_0]

    # 依次求所需的主成分
    while i <= pca_dims:
        # 从协方差矩阵中消去已求得的特征分量
        B -= (E_0 @ E_0)

        # 获取更新后的特征值和特征向量
        e_new, E_new = power_method(B, E_0, tol)
        e_arr.append(e_new)
        E_arr.append(E_new)

        # 继续求下一维
        i += 1
    # 返回所有特征值和特征向量
    return np.array(e_arr), np.array(E_arr)


@njit
def power_method(cov_prime, E_0, tol=1e-5):
    # 初始化特征值
    e_0 = 0
    e_1 = (E_0 @ cov_prime @ E_0) / (E_0 @ E_0)
    E_1 = (cov_prime @ E_0) / np.linalg.norm(cov_prime @ E_0)

    # 迭代直至特征值收敛
    while np.abs(e_0 - e_1) > tol:
        # 计算更新后的特征值
        e_1 = (E_0 @ cov_prime @ E_0) / (E_0 @ E_0)

        # 计算更新后的特征向量
        E_1 = (cov_prime @ E_0) / np.linalg.norm(cov_prime @ E_0)

        # 保存特征值和特征向量，供下一次迭代使用
        e_0 = e_1
        E_0 = E_1
    return e_1, E_1
