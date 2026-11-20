import numpy as np
import matplotlib.pyplot as plt
from detectors.erx import ERX


def quickstart_demo():
    """在合成数据上演示 ERX 高光谱逐行异常检测。

    生成一幅带有正方形异常区域的三维高光谱图像，
    再模拟线扫相机，逐条扫描线处理图像。
    热力图显示各像素的异常分数，颜色越亮表示分数越高。

    实时应用通常使用 while 循环，持续处理相机传来的扫描线。
    可参阅 1_real_time_example.py 中用数据模拟扫描线逐条到达的
    动态演示。
    """
    # 生成合成高光谱图像（500 个像素 × 300 条扫描线 × 90 个光谱波段）
    dummy_camera = np.random.rand(500, 300, 90)

    # 提高正方形区域内的各波段强度，模拟异常
    dummy_camera[275:300, 150:175, :] += 1

    # 初始化 ERX 检测器
    # - n_bands：输入的光谱波段数
    # - n_pixels：每条扫描线的像素数
    # - buffer_len：处理到第几条扫描线时开始输出分数
    # - n_projdims：稀疏随机投影的目标维数，从 n_bands 降到 n_projdims
    # - momentum：更新背景均值和协方差时，当前行统计量的权重
    model = ERX(n_bands=90,
                n_pixels=500,
                buffer_len=99,
                n_projdims=5,
                momentum=0.1)

    # 逐条扫描线处理图像
    img = []
    for i in range(dummy_camera.shape[1]):
        # 从模拟相机取下一条扫描线（500 个像素 × 90 个波段）
        x = dummy_camera[:, i]

        # 将这一行送入 ERX 检测器
        # 输出每个像素的异常分数（马氏距离）
        y = model.forward(x)

        # 保存异常分数，预热阶段返回 None 时用零填充
        img.append(y if y is not None else np.zeros(500))

    # 显示检测结果
    plt.figure(figsize=(10, 6))
    plt.imshow(np.array(img).T, aspect='auto', cmap='viridis')
    plt.colorbar(label='Anomaly Score')
    plt.xlabel('Line Number')
    plt.ylabel('Pixel Number')
    plt.title('ERX Anomaly Detection Results')
    plt.show()


if __name__ == "__main__":
    quickstart_demo()
