import numpy as np
import matplotlib.pyplot as plt
from detectors.erx import ERX


def real_time_demo(data_path=None):
    """动态演示 ERX 如何逐条扫描线检测异常。

    参数：
        data_path: 可选的高光谱数据 .npy 文件路径
                  输入形状应为 (pixels, lines, bands)
                  为 None 时使用合成数据
    """
    if data_path is None:
        n_pixels, n_lines, n_bands = 500, 1000, 90
        # 未提供数据路径时生成合成数据
        dummy_camera = np.random.rand(n_pixels, n_lines, n_bands)
        # 提高指定区域的强度，模拟异常
        dummy_camera[275:300, 150:175, :] += 5
    else:
        # 从文件加载数据
        dummy_camera = np.load(data_path)
        n_pixels, n_lines, n_bands = dummy_camera.shape

    # 初始化 ERX 检测器
    model = ERX(n_bands=n_bands,
                n_pixels=n_pixels,
                buffer_len=99,
                n_projdims=5,
                momentum=0.1)

    # 准备实时绘图
    plt.ion()
    fig, ax = plt.subplots(figsize=(12, 6))
    img_plot = ax.imshow(np.zeros((n_pixels, 1)), aspect='auto', cmap='viridis',
                         vmin=0, vmax=10)  # 设定初始色标范围
    plt.colorbar(img_plot, label='Anomaly Score')
    ax.set_xlabel('Line Number')
    ax.set_ylabel('Pixel Number')
    ax.set_title('ERX Real-Time Anomaly Detection')

    # 逐条处理扫描线
    i = 0
    img = []
    running = True

    # 记录异常分数的全局最小值和最大值，用于调整色标
    global_min = float('inf')
    global_max = float('-inf')

    try:
        while running:
            # 从模拟相机取下一条扫描线
            x = dummy_camera[:, i]

            # 处理当前行并获得异常分数
            y = model.forward(x)

            # 有异常分数时更新全局最小值和最大值
            if y is not None:
                global_min = min(global_min, y.min())
                global_max = max(global_max, y.max())
                img.append(y)
            else:
                # 预热阶段没有分数，用零填充这一行
                img.append(np.zeros(n_pixels))

            # 每处理 50 行刷新一次，最后不足 50 行时也刷新。
            if (i + 1) % 50 == 0 or i + 1 == dummy_camera.shape[1]:
                img_array = np.array(img).T
                img_plot.set_array(img_array)
                img_plot.set_extent([0, len(img), 0, n_pixels])

                # 背景初始化期间尚未产生有限的分数。
                if np.isfinite(global_min) and np.isfinite(global_max):
                    img_plot.set_clim(global_min, global_max)
                fig.canvas.draw_idle()
                fig.canvas.flush_events()

            if i + 1 >= dummy_camera.shape[1]:
                running = False
            else:
                i += 1

    except KeyboardInterrupt:
        print("Processing interrupted by user")

    # 关闭交互模式，显示最终结果
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    real_time_demo(data_path=None)
