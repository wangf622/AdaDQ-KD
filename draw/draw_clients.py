import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'  # 允许重复加载 OpenMP
import torch
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')
# 四种算法比较 FLDQ（00），AdaDQ（10），FLDQ+KD（01），AdaDQ+KD（11）
def moving_average(data, window_size=5):
    data_tensor = torch.tensor(data)
    cumsum = torch.cumsum(data_tensor, dim=0)
    smooth_data = (cumsum[window_size:] - cumsum[:-window_size]) / window_size
    # 为了保持原数组大小，填充前后
    smooth_data = torch.cat([data_tensor[:window_size - 1], smooth_data])
    return smooth_data




if __name__ == '__main__':
    num = 1
    #选择数据集
    if num == 1:
        # a1 = np.load(r'..\record\seed321_psu\algo\fashion-mnist_adsq0_KD0_sq2.0_alpha0.3_epsi36_num20_0123.npy')   # 蓝
        # b1 = np.load(r'..\record\seed321_psu\algo\fashion-mnist_adsq1_KD0_sq2.0_alpha0.3_epsi36_num20_0123.npy')    # 红
        # c1 = np.load(r'..\record\seed321_psu\algo\fashion-mnist_adsq0_KD1_sq2.0_alpha0.3_epsi36_num20_0123.npy')   # 黄
        # d1 = np.load(r'..\record\seed321_psu\algo\fashion-mnist_adsq1_KD1_sq2.0_alpha0.3_epsi36_num20_0123.npy')
        #
        # a2 = np.load(r'..\record\seed321_psu\algo\fashion-mnist_adsq0_KD0_sq2.0_alpha0.3_epsi36_time_num20_0123.npy')
        # b2 = np.load(r'..\record\seed321_psu\algo\fashion-mnist_adsq1_KD0_sq2.0_alpha0.3_epsi36_time_num20_0123.npy')
        # c2 = np.load(r'..\record\seed321_psu\algo\fashion-mnist_adsq0_KD1_sq2.0_alpha0.3_epsi36_time_num20_0123.npy')
        # d2 = np.load(r'..\record\seed321_psu\algo\fashion-mnist_adsq1_KD1_sq2.0_alpha0.3_epsi36_time_num20_0123.npy')

        a1 = np.load(r'..\record\seed321_psu\50clients\fashion-mnist_adsq0_KD1_sq2.0_alpha0.5_epsi36.0_num30_0123.npy')  # 蓝
        b1 = np.load(r'..\record\seed321_psu\50clients\fashion-mnist_adsq1_KD1_sq2.0_alpha0.5_epsi36.0_num30_0123.npy')  # 红
        c1 = np.load(r'..\record\seed321_psu\50clients\fashion-mnist_adsq0_KD1_sq2.0_alpha0.5_epsi36.0_num20_20clients.npy')  # 黄
        d1 = np.load(r'..\record\seed321_psu\50clients\fashion-mnist_adsq1_KD1_sq2.0_alpha0.5_epsi36.0_num20_20clients.npy')
        e1 = np.load(
            r'..\record\seed321_psu\50clients\fashion-mnist_adsq0_KD1_sq2.0_alpha0.5_epsi36.0_num50.npy')
        f1 = np.load(
            r'..\record\seed321_psu\50clients\fashion-mnist_adsq1_KD1_sq2.0_alpha0.5_epsi36.0_num50.npy')
        a2 = np.load(r'..\record\seed321_psu\50clients\fashion-mnist_adsq0_KD1_sq2.0_alpha0.5_epsi36.0_time_num30_0123.npy')
        b2 = np.load(r'..\record\seed321_psu\50clients\fashion-mnist_adsq1_KD1_sq2.0_alpha0.5_epsi36.0_time_num30_0123.npy')
        c2 = np.load(r'..\record\seed321_psu\50clients\fashion-mnist_adsq0_KD1_sq2.0_alpha0.5_epsi36.0_time_num20_0123.npy')
        d2 = np.load(r'..\record\seed321_psu\50clients\fashion-mnist_adsq1_KD1_sq2.0_alpha0.5_epsi36.0_time_num20_0123.npy')
        e2 = np.load(
            r'..\record\seed321_psu\50clients\fashion-mnist_adsq0_KD1_sq2.0_alpha0.5_epsi36.0_time_num50.npy')
        f2 = np.load(
            r'..\record\seed321_psu\50clients\fashion-mnist_adsq1_KD1_sq2.0_alpha0.5_epsi36.0_time_num50.npy')

        # fniid=-2, fiid=-1, ciid=-2, cniid=-2
        x = -2  # 原-1，round robin插值-2也行
        y = 11
        step = 3
        xxx = np.arange(0, y, 1) * step

    else:
        # a1 = np.load(r'..\record\seed123_psu\algo\cifar_adsq0_KD0_sq2.0_alpha0.3_epsi60_num20.npy')   # 蓝
        # b1 = np.load(r'..\record\seed123_psu\algo\cifar_adsq1_KD0_sq2.0_alpha0.3_epsi60_num20.npy')    # 红
        # c1 = np.load(r'..\record\seed123_psu\algo\cifar_adsq0_KD1_sq2.0_alpha0.3_epsi60_num20.npy')   # 黄
        # d1 = np.load(r'..\record\seed123_psu\algo\cifar_adsq1_KD1_sq2.0_alpha0.3_epsi60_num20.npy')
        #
        # a2 = np.load(r'..\record\seed123_psu\algo\cifar_adsq0_KD0_sq2.0_alpha0.3_epsi60_time_num20.npy')
        # b2 = np.load(r'..\record\seed123_psu\algo\cifar_adsq1_KD0_sq2.0_alpha0.3_epsi60_time_num20.npy')
        # c2 = np.load(r'..\record\seed123_psu\algo\cifar_adsq0_KD1_sq2.0_alpha0.3_epsi60_time_num20.npy')
        # d2 = np.load(r'..\record\seed123_psu\algo\cifar_adsq1_KD1_sq2.0_alpha0.3_epsi60_time_num20.npy')

        a1 = np.load(r'..\record\seed123_psu\50clients\cifar_adsq0_KD1_sq2.0_alpha0.5_epsi60.0_num30_20clients.npy')  # 蓝
        b1 = np.load(r'..\record\seed123_psu\50clients\cifar_adsq1_KD1_sq2.0_alpha0.5_epsi60.0_num30.npy')  # 红
        c1 = np.load(r'..\record\seed123_psu\50clients\cifar_adsq0_KD1_sq2.0_alpha0.5_epsi60.0_num20.npy')  # 黄
        d1 = np.load(r'..\record\seed123_psu\50clients\cifar_adsq1_KD1_sq2.0_alpha0.5_epsi60.0_num20.npy')
        e1 = np.load(r'..\record\seed123_psu\50clients\cifar_adsq0_KD1_sq2.0_alpha0.5_epsi60.0_num50.npy')  # 黄
        f1 = np.load(r'..\record\seed123_psu\50clients\cifar_adsq1_KD1_sq2.0_alpha0.5_epsi60.0_num50.npy')
        a2 = np.load(r'..\record\seed123_psu\50clients\cifar_adsq0_KD1_sq2.0_alpha0.5_epsi60.0_time_num30_0123.npy')
        b2 = np.load(r'..\record\seed123_psu\50clients\cifar_adsq1_KD1_sq2.0_alpha0.5_epsi60.0_time_num30.npy')
        c2 = np.load(r'..\record\seed123_psu\50clients\cifar_adsq0_KD1_sq2.0_alpha0.5_epsi60.0_time_num20.npy')
        d2 = np.load(r'..\record\seed123_psu\50clients\cifar_adsq1_KD1_sq2.0_alpha0.5_epsi60.0_time_num20.npy')
        e2 = np.load(r'..\record\seed123_psu\50clients\cifar_adsq0_KD1_sq2.0_alpha0.5_epsi60.0_time_num50.npy')
        f2 = np.load(r'..\record\seed123_psu\50clients\cifar_adsq1_KD1_sq2.0_alpha0.5_epsi60.0_time_num50.npy')

        # fniid=-2, fiid=-1, ciid=-2, cniid=-2
        x = -2  # 原-1，round robin插值-2也行
        y = 11
        step = 5
        xxx = np.arange(0, y, 1) * step
    # a1 = moving_average(a1_ori, window_size=5)
    # b1 = moving_average(b1_ori, window_size=5)
    # c1 = moving_average(c1_ori, window_size=5)
    # d1 = moving_average(d1_ori, window_size=5)





    a1 = list(a1)
    a1.append(a1[x])
    aa1 = []
    for i in range(y):
        k = i * step
        aa1.append(a1[k])

    b1 = list(b1)
    b1.append(b1[x])
    bb1 = []
    for i in range(y):
        k = i * step
        bb1.append(b1[k])

    c1 = list(c1)
    c1.append(c1[x])  # for cifar
    #c1.append((c1[24]*0.55+c1[27]*0.45))  # for fmnist
    cc1 = []
    for i in range(y):
        k = i * step
        cc1.append(c1[k])

    d1 = list(d1)
    d1.append(d1[x])  # for cifar
    #c1.append((c1[24]*0.55+c1[27]*0.45))  # for fmnist
    dd1 = []
    for i in range(y):
        k = i * step
        dd1.append(d1[k])

    e1 = list(e1)
    e1.append(e1[x])  # for cifar
    # c1.append((c1[24]*0.55+c1[27]*0.45))  # for fmnist
    ee1 = []
    for i in range(y):
        k = i * step
        ee1.append(e1[k])

    f1 = list(f1)
    f1.append(f1[x])  # for cifar
    # c1.append((c1[24]*0.55+c1[27]*0.45))  # for fmnist
    ff1 = []
    for i in range(y):
        k = i * step
        ff1.append(f1[k])


    m = 20

    a2 = list(a2)
    a2.append(a2[-1]+a2[m]-a2[m-1])
    aa2 = []
    for i in range(y):
        k = i * step
        aa2.append(a2[k])

    b2 = list(b2)
    b2.append(b2[-1]+b2[m]-b2[m-1])
    bb2 = []
    for i in range(y):
        k = i * step
        bb2.append(b2[k])

    c2 = list(c2)
    c2.append(c2[-1]+c2[m]-c2[m-1])
    cc2 = []
    for i in range(y):
        k = i * step
        cc2.append(c2[k])

    d2 = list(d2)
    d2.append(d2[-1]+d2[m]-d2[m-1])
    dd2 = []
    for i in range(y):
        k = i * step
        dd2.append(d2[k])

    e2 = list(e2)
    e2.append(e2[-1] + e2[m] - e2[m - 1])
    ee2 = []
    for i in range(y):
        k = i * step
        ee2.append(e2[k])

    f2 = list(f2)
    f2.append(f2[-1] + f2[m] - f2[m - 1])
    ff2 = []
    for i in range(y):
        k = i * step
        ff2.append(f2[k])



    # # 对横坐标数据除以 2
    # aa2 = np.array(aa2) / 2
    # bb2 = np.array(bb2) / 2
    # cc2 = np.array(cc2) / 2
    # dd2 = np.array(dd2) / 2

    x1 = np.arange(len(a1))
    x2 = np.arange(len(c1))


    # Apply Savitzky-Golay filter for smoothing
    window_length = 5 # Window size (must be odd)
    poly_order = 3     # Polynomial order for smoothing

    aa1_smooth = savgol_filter(aa1, window_length, poly_order)
    bb1_smooth = savgol_filter(bb1, window_length, poly_order)
    cc1_smooth = savgol_filter(cc1, window_length, poly_order)
    dd1_smooth = savgol_filter(dd1, window_length, poly_order)
    ee1_smooth = savgol_filter(ee1, window_length, poly_order)
    ff1_smooth = savgol_filter(ff1, window_length, poly_order)
    # plot loss curve
    plt.figure(figsize=(8, 6))
    plt.grid(True, alpha=0.3)
    # label='$\epsilon$=3'
    plt.plot(aa2, aa1_smooth, label='FLDQ-KD 30', color='b',marker='d',linestyle='-',markerfacecolor='none')
    plt.plot(bb2, bb1_smooth, label='AdaDQ-KD 30', color='r',marker='o',linestyle='-',markerfacecolor='none')
    plt.plot(cc2, cc1_smooth, label='FLDQ-KD 20', color='y', marker='p', linestyle='-', markerfacecolor='none')
    plt.plot(dd2, dd1_smooth, label='AdaDQ-KD 20', color='g', marker='s', linestyle='-', markerfacecolor='none')
    plt.plot(ee2, ee1_smooth, label='FLDQ-KD 50', color='black', marker='v', linestyle='-', markerfacecolor='none')
    plt.plot(ff2, ff1_smooth, label='AdaDQ-KD 50', color='orange', marker='v', linestyle='-', markerfacecolor='none')


    plt.xlabel('Training Time(s)', fontsize=12)
    plt.ylabel('Test Accuracy(%)', fontsize=12)
    plt.legend(loc='lower right', fontsize=10)

    # 添加网格
    plt.grid(True, linestyle='--', alpha=0.5)

    # 设置坐标轴范围
    plt.xlim(left=0)

    # 调整布局
    plt.tight_layout()

    plt.savefig(r'..\record\FMNIST_clients.pdf' if num==1 else r'..\record\CIFAR_clients.pdf' , format='pdf', dpi=300, bbox_inches='tight')

    # 显示图表
    plt.show()