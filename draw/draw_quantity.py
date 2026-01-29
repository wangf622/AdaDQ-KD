from stringprep import b1_set

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')

if __name__ == '__main__':

    x = -1

    # a1 = np.load(
    #     r'..\record\seed1337_psu\quantity\fashion-mnist_adsq0_KD1_sq2.0_alpha0.1_epsi60_time_num10.npy')[x]  # 蓝
    # b1 = np.load(
    #     r'..\record\seed1337_psu\quantity\fashion-mnist_adsq0_KD1_sq2.0_alpha0.1_epsi60_time_num15.npy')[x]  # 红
    # c1 = np.load(
    #     r'..\record\seed1337_psu\quantity\fashion-mnist_adsq0_KD1_sq2.0_alpha0.1_epsi60_time_num20.npy')[x]  # 绿
    # d1 = np.load(
    #     r'..\record\seed1337_psu\quantity\fashion-mnist_adsq0_KD1_sq2.0_alpha0.1_epsi60_time_num25.npy')[x]  # 黄
    # e1 = np.load(
    #     r'..\record\seed1337_psu\quantity\fashion-mnist_adsq0_KD1_sq2.0_alpha0.1_epsi60_time_num30.npy')[x]  # 黑
    #
    #
    # a2 = np.load(
    #     r'..\record\seed1337_psu\quantity\fashion-mnist_adsq1_KD1_sq2.0_alpha0.1_epsi60_time_num10.npy')[x]  # 蓝
    # b2 = np.load(
    #     r'..\record\seed1337_psu\quantity\fashion-mnist_adsq1_KD1_sq2.0_alpha0.1_epsi60_time_num15.npy')[x]  # 红
    # c2 = np.load(
    #     r'..\record\seed1337_psu\quantity\fashion-mnist_adsq1_KD1_sq2.0_alpha0.1_epsi60_time_num20.npy')[x]  # 绿
    # d2 = np.load(
    #     r'..\record\seed1337_psu\quantity\fashion-mnist_adsq1_KD1_sq2.0_alpha0.1_epsi60_time_num25.npy')[x]  # 黄
    # e2 = np.load(
    #     r'..\record\seed1337_psu\quantity\fashion-mnist_adsq1_KD1_sq2.0_alpha0.1_epsi60_time_num30.npy')[x]  # 黑

   #
   # # 下面是精度读取
   #  a3 = np.load(
   #      r'..\record\seed1337_psu\quantity\fashion-mnist_adsq1_KD1_sq2.0_alpha0.1_epsi60_num10.npy')[x]  # 蓝
   #  b3 = np.load(
   #      r'..\record\seed1337_psu\quantity\fashion-mnist_adsq1_KD1_sq2.0_alpha0.1_epsi60_num15.npy')[x]  # 红
   #  c3 = np.load(
   #      r'..\record\seed1337_psu\quantity\fashion-mnist_adsq1_KD1_sq2.0_alpha0.1_epsi60_num20.npy')[x]  # 绿
   #  d3 = np.load(
   #      r'..\record\seed1337_psu\quantity\fashion-mnist_adsq1_KD1_sq2.0_alpha0.1_epsi60_num25.npy')[x]  # 黄
   #  e3 = np.load(
   #      r'..\record\seed1337_psu\quantity\fashion-mnist_adsq1_KD1_sq2.0_alpha0.1_epsi60_num30.npy')[x]  # 黑
   #
   #  a4 = np.load(
   #      r'..\record\seed1337_psu\quantity\fashion-mnist_adsq0_KD1_sq2.0_alpha0.1_epsi60_num10.npy')[x]  # 蓝
   #  b4 = np.load(
   #      r'..\record\seed1337_psu\quantity\fashion-mnist_adsq0_KD1_sq2.0_alpha0.1_epsi60_num15.npy')[x]  # 红
   #  c4 = np.load(
   #      r'..\record\seed1337_psu\quantity\fashion-mnist_adsq0_KD1_sq2.0_alpha0.1_epsi60_num20.npy')[x]  # 绿
   #  d4 = np.load(
   #      r'..\record\seed1337_psu\quantity\fashion-mnist_adsq0_KD1_sq2.0_alpha0.1_epsi60_num25.npy')[x]  # 黄
   #  e4 = np.load(
   #      r'..\record\seed1337_psu\quantity\fashion-mnist_adsq0_KD1_sq2.0_alpha0.1_epsi60_num30.npy')[x]  # 黑


    # a1 = np.load(
    #     r'..\record\seed1337_psu\quantity\cifar_adsq0_KD1_sq4.0_alpha0.1_quantity10_time.npy')[x]  # 蓝
    # b1 = np.load(
    #     r'..\record\seed1337_psu\quantity\cifar_adsq0_KD1_sq4.0_alpha0.1_quantity15_time.npy')[x]  # 红
    # c1 = np.load(
    #     r'..\record\seed1337_psu\quantity\cifar_adsq0_KD1_sq4.0_alpha0.1_quantity20_time.npy')[x]  # 绿
    # d1 = np.load(
    #     r'..\record\seed1337_psu\quantity\cifar_adsq0_KD1_sq4.0_alpha0.1_quantity25_time.npy')[x]  # 黄
    # e1 = np.load(
    #     r'..\record\seed1337_psu\quantity\cifar_adsq0_KD1_sq4.0_alpha0.1_quantity30_time.npy')[x]  # 黑
    #
    #
    # a2 = np.load(
    #     r'..\record\seed1337_psu\quantity\cifar_adsq1_KD1_sq4.0_alpha0.1_quantity10_time.npy')[x]  # 蓝
    # b2 = np.load(
    #     r'..\record\seed1337_psu\quantity\cifar_adsq1_KD1_sq4.0_alpha0.1_quantity15_time.npy')[x]  # 红
    # c2 = np.load(
    #     r'..\record\seed1337_psu\quantity\cifar_adsq1_KD1_sq4.0_alpha0.1_quantity20_time.npy')[x]  # 绿
    # d2 = np.load(
    #     r'..\record\seed1337_psu\quantity\cifar_adsq1_KD1_sq4.0_alpha0.1_quantity25_time.npy')[x]  # 黄
    # e2 = np.load(
    #     r'..\record\seed123_psu\quantity\cifar_adsq1_KD1_sq4.0_alpha0.1_quantity30_time.npy')[x]  # 黑

    # 下面是精度读取

    num = 2
    if num ==1:
        a1 = 309.11
        b1 = 308.75
        c1 = 370.51
        d1 = 394.95
        e1 = 395.27

        a2 = 215.94
        b2 = 273.79
        c2 = 317.01
        d2 = 350.41
        e2 = 363.97
    else:
        a1 = np.load(
            r'..\record\seed123_psu\quantity\cifar_adsq0_KD1_sq4.0_alpha0.1_quantity10_time.npy')[x]  # 蓝
        b1 = np.load(
            r'..\record\seed123_psu\quantity\cifar_adsq0_KD1_sq4.0_alpha0.1_quantity15_time.npy')[x]  # 红
        c1 = np.load(
            r'..\record\seed123_psu\quantity\cifar_adsq0_KD1_sq4.0_alpha0.1_quantity20_time.npy')[x]  # 绿
        d1 = np.load(
            r'..\record\seed123_psu\quantity\cifar_adsq0_KD1_sq4.0_alpha0.1_quantity25_time.npy')[x]  # 黄
        e1 = np.load(
            r'..\record\seed123_psu\quantity\cifar_adsq0_KD1_sq4.0_alpha0.1_quantity30_time.npy')[x]  # 黑


        a2 = np.load(
            r'..\record\seed123_psu\quantity\cifar_adsq1_KD1_sq4.0_alpha0.1_quantity10_time.npy')[x]  # 蓝
        b2 = np.load(
            r'..\record\seed123_psu\quantity\cifar_adsq1_KD1_sq4.0_alpha0.1_quantity15_time.npy')[x]  # 红
        c2 = np.load(
            r'..\record\seed123_psu\quantity\cifar_adsq1_KD1_sq4.0_alpha0.1_quantity20_time.npy')[x]  # 绿
        d2 = np.load(
            r'..\record\seed123_psu\quantity\cifar_adsq1_KD1_sq4.0_alpha0.1_quantity25_time.npy')[x]  # 黄
        e2 = np.load(
            r'..\record\seed123_psu\quantity\cifar_adsq1_KD1_sq4.0_alpha0.1_quantity30_time.npy')[x]  # 黑

    base = [a1,b1,c1,d1,e1]
    straggler = [a2,b2,c2,d2,e2]
    print(np.round(base, 2), np.round(straggler, 2))
    # base2 = [a3, b3, c3, d3, e3]
    # straggler2 = [a4, b4, c4, d4, e4]
    # print(np.round(base2, 2), np.round(straggler2, 2))
    plt.figure(figsize=(8, 6))
    plt.rcParams['font.sans-serif'] = ['simHei']
    plt.rcParams['axes.unicode_minus'] = False

    x_width = [1, 2, 3, 4, 5,]
    x1_width = [i + 0.25 for i in x_width]  # 画图的中点处坐标
    x2_width = [i + 0.125 for i in x_width]
    xtext = ['P=10', 'P=15', 'P=20', 'P=25', 'P=30',]
    xloc = x2_width

    plt.bar(x_width, base, width=0.25, label='FLDQ-KD', color='g', hatch='//')
    plt.bar(x1_width, straggler, width=0.25, label='AdaDQ-KD', color='b', hatch='--')

    plt.xticks(xloc, xtext)
    plt.grid()
    if num == 1:
        plt.ylim(0,450)
    else:
        plt.ylim(0, 800)

    plt.xlabel('Number of Participating Clients', fontsize=12)
    plt.ylabel('Training Time(s)', fontsize=12)
    plt.legend(loc='upper left', fontsize=10)

    # 调整布局
    plt.tight_layout()

    plt.savefig(r'..\record\FMNIST_numer_bar.pdf' if num ==1 else r'..\record\CIFAR_numer_bar.pdf', format='pdf', dpi=300, bbox_inches='tight')

    # 显示图表
    plt.show()

