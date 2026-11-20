import numpy as np
from tqdm import tqdm
from abc import ABC, abstractmethod
from timeit import default_timer as timer


class Detector(ABC):
    """
    逐行异常检测器的抽象基类。
    """
    # 接收一条扫描线，更新检测器状态并返回检测结果
    @abstractmethod
    def forward(self, x):
        pass

    # 将检测器恢复到初始状态，例如清空缓冲区和计数器
    @abstractmethod
    def reset(self):
        pass


class Sampler:
    """
    用于从预先采集的数据中取样的通用采样器。
    在这里通常用于逐条读取高光谱图像的扫描线。
    """
    def __init__(self, array, axis=0, reverse=False):
        """
        :param array: 保存数据集的 NumPy 数组。
        :param axis: 要逐步取样的轴。
        :param reverse: 是否按反向顺序采样。
        """
        # 保存实例属性
        self.axis = axis
        self.array = array
        self.len = array.shape[axis]
        self.reverse = reverse

        # 保存当前采样位置的索引
        self.idx = 0

    def get_sample(self):
        """
        :return: 数据集中的下一个样本。
        """
        # 获取下一个样本
        if self.reverse is False:
            sample = self.array.take(indices=self.idx, axis=self.axis)
        else:
            sample = self.array.take(indices=-self.idx, axis=self.axis)

        # 将索引移到下一位置，到达数组末尾时回到开头
        self.idx += 1
        if self.idx >= self.len:
            self.idx = 0
        return sample

    def reset(self):
        """
        将采样位置重置到数据集开头。
        """
        self.idx = 0


class DetectionSimulator:
    """
    把采样器输出的高光谱扫描线依次送入检测器的仿真器。
    """
    def __init__(self, sampler, detector):
        """
        sampler: 模拟推扫式相机逐行采集的采样器。
        detector: 接收扫描线并执行异常检测的检测器。
        """
        self.sampler = sampler
        self.detector = detector

        self.lines = sampler.len
        self.sampler_size = [sampler.array.shape[0], sampler.array.shape[1]]

        # 读取检测器的行偏移量，未定义时取 0
        self.line_offset = getattr(self.detector, 'line_offset', 0)

    def run(self, disable_progress_bar=False, save_results=True):
        """
        :param disable_progress_bar: 是否关闭 tqdm 进度条。
        :param save_results: 是否保存检测输出供后续评估。
        :return: 检测结果与检测器处理每行的平均耗时。
        """
        # 初始化数组，用于存放全部异常检测结果
        if save_results:
            detection_results = np.zeros(shape=self.sampler_size)
        else:
            detection_results = None

        # 重置采样器和检测器
        self.sampler.reset()
        self.detector.reset()

        # 按顺序处理每条扫描线，输入只来自当前及已到达的扫描线
        avg_processing_time = 0
        for i in tqdm(range(self.lines), disable=disable_progress_bar):
            # 获取当前样本
            hs_line = self.sampler.get_sample()

            # 开始计时
            start_time = timer()

            # 获取检测结果并更新检测器状态
            y_pred = self.detector.forward(hs_line)

            # 累加当前行的处理耗时
            end_time = timer()
            avg_processing_time += end_time - start_time

            # 检查是否有检测结果
            # 无检测结果时保留对应位置的初始值 0
            if y_pred is not None and save_results is True:
                # 将检测结果写入数组
                detection_results[:, i - self.line_offset] = y_pred

        # 计算检测器平均处理每条扫描线的耗时
        avg_processing_time /= self.lines

        # 返回结果
        return detection_results, avg_processing_time


def get_predictions_from_md(md: np.ndarray,
                            normalise_md: bool = False,
                            threshold: float = None,
                            classifier=None,
                            classifier_kwargs: dict = None):
    """
    对不同检测器输出的马氏距离进行统一后处理。
    给定阈值或分类器时生成异常预测，否则返回马氏距离。
    :param md: 一条扫描线上各像素的马氏距离，存为一维数组。
    :param normalise_md: 是否按行标准化马氏距离。
    :param threshold: 异常判定阈值，马氏距离超过该值的像素视为异常。
            默认值为 None，此时返回原始或标准化后的马氏距离。
    :param classifier: 根据马氏距离判定像素是否异常的
            分类器对象或函数。
    :param classifier_kwargs: 传给分类器的关键字参数字典。
    :return:
    """
    # 启用标准化时，使用本行马氏距离的均值和标准差对其标准化
    if normalise_md:
        md = (md - md.mean()) / md.std()

    # 使用分类器并返回异常预测结果
    if classifier:
        if classifier_kwargs:
            y_pred = classifier(md, **classifier_kwargs)
        else:
            y_pred = classifier(md)
        return y_pred

    # 根据阈值返回异常预测结果
    elif threshold:
        y_pred = np.where(md > threshold, 1, 0)
        return y_pred

    # 其余情况下返回马氏距离（原始值或标准化后的值）
    else:
        return md
