import numpy as np
from collections import deque
from scipy.spatial import distance
from utils.simulation_core import Detector
from sklearn.random_projection import SparseRandomProjection


class ERXwAblation(Detector):
    """
    用于消融实验的 ERX 变体。将 n_projdims 或 momentum 设为 None，
    可分别关闭相应组件。n_projdims 为 None 时跳过稀疏随机投影；
    momentum 为 None 时使用 Welford 算法逐步累积均值和协方差。
    """
    def __init__(self,
                 n_bands: int,
                 n_pixels: int,
                 buffer_len: int,
                 n_projdims: int = 10,
                 momentum: float = 0.01,
                 line_offset: int = 0,
                 normalise_md: bool = False):
        """
        :param n_bands: 高光谱波段数（通道数）。
        :param n_pixels: 每条扫描线的像素数。
        :param buffer_len: 滚动缓冲区最多可存放的扫描线数。
        :param n_projdims: 稀疏随机投影的目标维数。
        :param momentum: 当前输入行的均值和协方差在更新时所占的权重。
                更新前的均值和协方差所占的权重为 1 - momentum。
        :param line_offset: 当前输入行与输出结果所对应的扫描线之间的行数差。
                例如 line_offset = 1 时，输出最近采集的倒数第二行的结果。
        :param normalise_md: 是否按行标准化马氏距离。
        """
        # 将输入参数保存为实例属性
        self.n_bands = n_bands
        self.n_pixels = n_pixels
        self.momentum = momentum
        self.n_projdims = n_projdims
        self.buffer_len = buffer_len
        self.line_offset = line_offset
        self.normalise_md = normalise_md

        # 创建缓冲区
        self.buffer = deque(maxlen=buffer_len)

        # 初始化随输入更新的状态变量
        self.cov = None
        self.mean = None
        self.line_count = 0

        # 构造乘以小系数的单位矩阵，并创建降维对象
        if self.n_projdims:
            self.I_small = np.identity(n_projdims) * 1e-5
            self.random_projector = SparseRandomProjection(n_components=n_projdims)
            self.random_projector.fit(X=np.ones(shape=(n_pixels, n_bands)))
        else:
            self.I_small = np.identity(n_bands) * 1e-5

    # 接收一条扫描线，输出异常检测结果
    def forward(self, x):
        """
        :param x: 一条高光谱扫描线，形状为 (n_pixels, n_bands)。
        :return: 形状为 (n_pixels,) 的异常检测输出，预热时返回 None。
        """
        # 将像素的高光谱向量投影到更低维
        if self.n_projdims:
            z = self.random_projector.transform(x)
        else:
            z = x

        # 计算当前行的均值和协方差
        line_mean = z.mean(axis=0)
        line_cov = np.cov(z, rowvar=False) + self.I_small

        # 更新背景统计量
        if self.line_count == 0:
            # 用首行的统计量初始化背景
            self.mean = line_mean
            self.cov = line_cov
        else:
            if self.momentum:
                # 指数移动更新统计量
                self.mean -= (self.mean - line_mean) * self.momentum
                self.cov -= (self.cov - line_cov) * self.momentum
            else:
                # 用 Welford 算法逐步累积统计量
                total_pixels = self.n_pixels * self.line_count

                # 更新全局均值
                delta = line_mean - self.mean
                self.mean = ((total_pixels * self.mean + self.n_pixels * line_mean) /
                        (self.line_count * self.n_pixels + self.n_pixels))

                # 更新全局协方差
                cov_delta = np.outer(delta, delta)  # 计算均值差向量的外积
                self.cov = ((total_pixels * self.cov + (self.n_pixels - 1) * line_cov +
                            (total_pixels * self.n_pixels) / (total_pixels + self.n_pixels) * cov_delta)
                            / (total_pixels + self.n_pixels - 1))

        # 将当前扫描线加入缓冲区
        self.line_count += 1
        self.buffer.append(z)

        # 检查缓冲区是否已填满，填满后开始检测
        if self.line_count >= self.buffer_len:
            # 使用 Cholesky 分解计算马氏距离
            delta = self.buffer[-self.line_offset - 1] - self.mean
            md = mahalanobis_cholesky(delta=delta,
                                      cov=self.cov,
                                      I_small=self.I_small)

            # 启用标准化时，使用本行马氏距离的均值和标准差对其标准化
            if self.normalise_md:
                md = (md - md.mean()) / md.std()
            return md

        # 缓冲区尚未填满时返回 None
        else:
            return None

    # 重置检测器
    def reset(self):
        self.cov = None
        self.mean = None
        self.line_count = 0
        self.buffer = deque(maxlen=self.buffer_len)
        if self.n_projdims:
            self.random_projector = SparseRandomProjection(n_components=self.n_projdims)
            self.random_projector.fit(X=np.ones(shape=(self.n_pixels, self.n_bands)))


def mahalanobis_cholesky(delta, cov, I_small):
    # 对矩阵进行 Cholesky 分解，得到下三角因子
    L = np.linalg.cholesky(cov + I_small)

    # 通过前向代入求解三角方程，再取范数得到马氏距离
    Z = np.linalg.solve(L, delta.T)
    return np.linalg.norm(Z, axis=0)


class ERX_R(Detector):
    """
    使用相关矩阵计算马氏距离的 ERX 变体。
    实现发表于以下论文：
    Garske, Samuel and Evans, Bradley and Artlett, Christopher and Wong, KC, 2024.
    ERX - a Fast Real-Time Anomaly Detection Algorithm for Hyperspectral Line-Scanning
    arXiv 预印本 arXiv:2408.14947
    """
    def __init__(self,
                 n_bands: int,
                 n_pixels: int,
                 buffer_len: int,
                 momentum: float = 0.01,
                 line_offset: int = 0,
                 normalise_md: bool = False,
                 threshold: float = None,
                 classifier=None,
                 classifier_kwargs: dict = None):
        """
        :param n_bands: 高光谱波段数（通道数）。
        :param n_pixels: 每条扫描线的像素数。
        :param buffer_len: 滚动缓冲区最多可存放的扫描线数。
        :param momentum: 当前输入行的相关矩阵在更新时所占的权重。
                更新前的相关矩阵所占的权重为 1 - momentum。
        :param line_offset: 当前输入行与输出结果所对应的扫描线之间的行数差。
        例如 line_offset = 1 时，输出最近采集的倒数第二行的结果。
        :param normalise_md: 是否按行标准化马氏距离。
        :param threshold: 预留的异常阈值参数，当前检测流程未使用。
        未指定分类器时，返回原始或标准化后的马氏距离。
        :param classifier: 根据马氏距离判定像素是否异常的
        分类器对象或函数。
        :param classifier_kwargs: 传给分类器的关键字参数字典。
        """

        # 将输入参数保存为实例属性
        self.n_bands = n_bands
        self.n_pixels = n_pixels
        self.momentum = momentum
        self.threshold = threshold
        self.classifier = classifier
        self.buffer_len = buffer_len
        self.line_offset = line_offset
        self.normalise_md = normalise_md
        self.classifier_kwargs = classifier_kwargs

        # 创建缓冲区
        self.buffer = deque(maxlen=buffer_len)

        # 初始化随输入更新的状态变量
        self.corr = None
        self.line_count = 0
        self.zero_mean = np.zeros((1, n_bands))
        self.I_mini = np.identity(n_bands) * 1e-5

    # forward 接收一条扫描线并输出异常检测结果
    def forward(self, x):
        """
        :param x: 一条高光谱扫描线，形状为 (n_pixels, n_bands)。
        :return: 形状为 (n_pixels,) 的异常检测输出，预热时返回 None。
        """
        # 将当前扫描线加入缓冲区
        self.line_count += 1
        self.buffer.append(x)

        # 计算当前行的相关矩阵
        line_corr = (x.T @ x) / self.n_pixels

        # 更新背景统计量
        if self.line_count == 1:
            # 用首行估计初始统计量
            self.corr = line_corr
        else:
            # 指数移动更新统计量
            self.corr -= (self.corr - line_corr) * self.momentum

        # 求相关矩阵的逆，用于计算马氏距离
        inv_corr = np.linalg.inv(self.corr)

        # 检查缓冲区是否已填满
        if self.line_count >= self.buffer_len:
            # 计算马氏距离
            md = distance.cdist(self.buffer[-self.line_offset - 1],
                                self.zero_mean,
                                metric='mahalanobis',
                                VI=inv_corr).flatten()

            # 启用标准化时，使用本行马氏距离的均值和标准差对其标准化
            if self.normalise_md:
                md = (md - md.mean()) / md.std()

            # 使用分类器并返回异常预测结果
            if self.classifier:
                if self.classifier_kwargs:
                    y_pred = self.classifier(md, **self.classifier_kwargs)
                else:
                    y_pred = self.classifier(md)
                return y_pred

            # # 根据阈值返回异常预测结果
            # elif self.threshold:
            #     y_pred = np.where(md > self.threshold, 1, 0)
            #     return y_pred

            # 其余情况下返回马氏距离（原始值或标准化后的值）
            else:
                return md

            # 缓冲区尚未填满时返回 None
        else:
            return None

    # 重置检测器
    def reset(self):
        self.corr = None
        self.line_count = 0
        self.buffer = deque(maxlen=self.buffer_len)
