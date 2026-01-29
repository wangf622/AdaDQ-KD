import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'  # 允许重复加载 OpenMP
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')
import torch

# 定义移动平均平滑函数
def moving_average(data, window_size=3):
    """
    对数据进行移动平均平滑
    Args:
        data (list or np.array): 输入数据
        window_size (int): 滑动窗口大小
    Returns:
        np.array: 平滑后的数据
    """
    data_tensor = torch.tensor(data, dtype=torch.float32)
    cumsum = torch.cumsum(data_tensor, dim=0)
    cumsum[window_size:] = cumsum[window_size:] - cumsum[:-window_size]
    smoothed_data = cumsum[window_size - 1:] / window_size
    smoothed_data = torch.cat((data_tensor[:window_size - 1], smoothed_data))  # 保持数组长度一致
    return smoothed_data.numpy()

if __name__ == '__main__':
    num = 1
    if num == 1:
        a1 = np.load(
            r'..\record\seed321_psu\sq\fashion-mnist_adsq1_KD1_sq0.75_alpha0.3_epsi36_num20.npy')  # 蓝
        b1 = np.load(
            r'..\record\seed321_psu\sq\fashion-mnist_adsq1_KD1_sq1.0_alpha0.3_epsi36_num20.npy')  # 红
        c1 = np.load(
            r'..\record\seed321_psu\sq\fashion-mnist_adsq1_KD1_sq2.0_alpha0.3_epsi36_num20.npy')  # 绿
        d1 = np.load(
            r'..\record\seed321_psu\sq\fashion-mnist_adsq1_KD1_sq3.0_alpha0.3_epsi36_num20.npy')  # 黄
        e1 = np.load(r'..\record\seed321_psu\sq\fashion-mnist_adsq1_KD1_sq10.0_alpha0.3_epsi36.0_num20.npy')  # 黑

        x = -1  # 原-1，round robin插值-2也行
        y = 11
        step = 3
    else:
        a1 = np.load(
            r'..\record\seed123_psu\sq\cifar_adsq1_KD1_sq0.75_alpha0.3_epsi60_num20.npy')  # 蓝
        b1 = np.load(
            r'..\record\seed123_psu\sq\cifar_adsq1_KD1_sq1.0_alpha0.3_epsi60_num20.npy')  # 红
        c1 = np.load(
            r'..\record\seed123_psu\sq\cifar_adsq1_KD1_sq2.0_alpha0.3_epsi60_num20.npy')  # 绿
        d1 = np.load(
            r'..\record\seed123_psu\sq\cifar_adsq1_KD1_sq3.0_alpha0.3_epsi60_num20.npy')  # 黄
        e1 = np.load(r'..\record\seed123_psu\sq\cifar_adsq1_KD1_sq10.0_alpha0.3_epsi60.0_num20.npy')  # 黑

        x = -1  # 原-1，round robin插值-2也行
        y = 11
        step = 5
    xxx = np.arange(0, y, 1) * step
    # xxx = np.arange(30)
    def prepare_data(data, x, y, step):
        data = list(data)
        data.append(data[x])
        processed_data = []
        for i in range(y):
            k = i * step
            processed_data.append(data[k])
        return processed_data

    # 预处理数据
    aa1 = prepare_data(a1, x, y, step)
    bb1 = prepare_data(b1, x, y, step)
    cc1 = prepare_data(c1, x, y, step)
    dd1 = prepare_data(d1, x, y, step)
    ee1 = prepare_data(e1, x, y, step)



    # 平滑数据
    window_size = 2  # 滑动窗口大小，可调整
    aa1_smoothed = moving_average(aa1, window_size=window_size)
    bb1_smoothed = moving_average(bb1, window_size=window_size)
    cc1_smoothed = moving_average(cc1, window_size=window_size)
    dd1_smoothed = moving_average(dd1, window_size=window_size)
    ee1_smoothed = moving_average(ee1, window_size=window_size)


    # 绘制平滑后的曲线
    plt.figure(figsize=(8, 6))
    plt.grid(True, alpha=0.3)
    plt.plot(xxx, aa1_smoothed, label='${n_0}=0.75$', color='b', marker='d', linestyle='-', markerfacecolor='none')
    plt.plot(xxx, bb1_smoothed, label='${n_0}=1.0$', color='r', marker='o', linestyle='-', markerfacecolor='none')
    plt.plot(xxx, cc1_smoothed, label='${n_0}=2.0$', color='g', marker='p', linestyle='-', markerfacecolor='none')
    plt.plot(xxx, dd1_smoothed, label='${n_0}=3.0$', color='c', marker='s', linestyle='-', markerfacecolor='none')
    plt.plot(xxx, ee1_smoothed, label='${n_0}=10.0$', color='m', marker='d', linestyle='-', markerfacecolor='none')

    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Test Accuracy(%)', fontsize=12)
    plt.legend(loc='lower right', fontsize=10)  # 将图例位置调整到左上角
    # 添加网格
    plt.grid(True, linestyle='--', alpha=0.5)

    # 设置坐标轴范围
    plt.xlim(left=0)

    # 调整布局
    plt.tight_layout()

    plt.savefig(r'..\record\FMNIST_sq_new.pdf' if num ==1 else r'..\record\CIFAR_sq_new.pdf', format='pdf', dpi=300, bbox_inches='tight')

    # 显示图表
    plt.show()