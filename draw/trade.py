
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')

if __name__ == '__main__':

    a1 = np.load(
        r'..\record\seed123_psu\10clients\cifar_adsq0_KD1_sq2.0_alpha0.3_epsi60_suan_num10.npy',allow_pickle=1).item()  # 蓝
    b1 = np.load(
        r'..\record\seed123_psu\10clients\cifar_adsq0_KD1_sq2.0_alpha0.3_epsi60_tong_num10.npy',allow_pickle=1).item()  # 红
    c1 = []
    d1 = []
    print(a1)
    print(b1)
    for i in range(10):
        c1.append(a1[i])
        d1.append(b1[i])



    a2 = np.load(
        r'..\record\seed123_psu\10clients\cifar_adsq1_KD1_sq2.0_alpha0.3_epsi60_suan_num10.npy',allow_pickle=1).item()  # 蓝
    b2 = np.load(
        r'..\record\seed123_psu\10clients\cifar_adsq1_KD1_sq2.0_alpha0.3_epsi60_tong_num10.npy',allow_pickle=1).item()  # 红
    print(a2)
    print(b2)
    c2 = []
    d2 = []
    for i in range(10):
        c2.append(a2[i])
        d2.append(b2[i])


    # a3 = np.load(
    #     r'F:\True BS\adapative noise\record\seed123_psu\ciid\sparse\number_clients\ciid\10\t_suan.npy',allow_pickle=1).item()  # 蓝
    # b3 = np.load(
    #     r'F:\True BS\adapative noise\record\seed123_psu\ciid\sparse\number_clients\ciid\10\t_tong.npy',allow_pickle=1).item()  # 红
    # c3 = []
    # d3 = []
    # for i in range(10):
    #     c3.append(a3[i])
    #     d3.append(b3[i])
    plt.figure(figsize=(8, 6))

    plt.rcParams['font.sans-serif'] = ['simHei']
    plt.rcParams['axes.unicode_minus'] = False

    wi_z = 2.0
    wi_d = 0.45

    x_width_o = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    x_width = np.array(x_width_o) * wi_z
    x1_width = [i + wi_d for i in x_width]  # 画图的中点处坐标
    x3_width = [i + wi_d/2 for i in x_width]
    x2_width = [i + wi_d for i in x1_width]
    xtext = ['$C_1$','$C_2$','$C_3$','$C_4$','$C_5$','$C_6$','$C_7$','$C_8$','$C_9$','$C_{10}$',]
    xloc = x3_width

    plt.bar(x_width, c1, width=wi_d, label='$T^{comp}(FLDQ-KD)$', color='g', hatch='//')
    plt.bar(x1_width, c2, width=wi_d, label='$T^{comp}(AdaDQ-KD)$', color='b', hatch='--')
    # plt.bar(x2_width, c3, width=wi_d, label='$T^{comp}(S-AdaDQ)$', color='r', hatch='xx')
    plt.bar(x_width, d1, width=wi_d, bottom=c1, label='$T^{comm}(FLDQ-KD)$', color='y', hatch='//')
    plt.bar(x1_width, d2, width=wi_d, bottom=c2, label='$T^{comm}(AdaDQ-KD)$', color='c', hatch='--')
    # plt.bar(x2_width, d3, width=wi_d, bottom=c3, label='$T^{comm}(S-AdaDQ)$', color='m', hatch='xx')
    plt.xticks(xloc, xtext)
    plt.grid()
    plt.ylim(0, 10)

    plt.xlabel('Each Participating Client', fontsize=12)
    plt.ylabel('Time(s)', fontsize=12)
    plt.legend(loc='upper left', fontsize=10)

    # 调整布局
    plt.tight_layout()

    plt.savefig(r'..\record\trade.pdf' , format='pdf',
                dpi=300, bbox_inches='tight')

    # 显示图表
    plt.show()

