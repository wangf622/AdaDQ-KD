import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
import numpy as np
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use('TkAgg')


def moving_average(data, window_size=5):
    data_tensor = torch.tensor(data)
    cumsum = torch.cumsum(data_tensor, dim=0)
    smooth_data = (cumsum[window_size:] - cumsum[:-window_size]) / window_size
    smooth_data = torch.cat([data_tensor[:window_size - 1], smooth_data])
    return smooth_data.numpy()


def process_single_data(data_list, x=-2, y=11, step=3, m=20):
    """处理单组数据"""
    data = list(data_list)
    data.append(data[x])

    result = []
    for i in range(y):
        k = i * step
        result.append(data[k])
    return result


def process_time_data(time_list, y=11, step=3, m=20):
    """处理时间数据"""
    time_data = list(time_list)
    time_data.append(time_data[-1] + time_data[m] - time_data[m - 1])

    result = []
    for i in range(y):
        k = i * step
        result.append(time_data[k])
    return np.array(result)


if __name__ == '__main__':
    num = 2 #1-FMNIST 2-CIFAR
    # 选择数据集
    if num == 1:
        # 三组随机种子数据 - 假设您有三组不同的种子文件
        # 第一组算法数据 (三个随机种子)
        a1_seeds = [
            np.load(r'..\record\seed321_psu\12272245.npy'),
            np.load(r'..\record\seed4_psu\12272316.npy'),
            np.load(r'..\record\seed5_psu\12272328.npy')
        ]

        b1_seeds = [
            np.load(r'..\record\seed321_psu\12280906.npy'),
            np.load(r'..\record\seed4_psu\12280846.npy'),
            np.load(r'..\record\seed5_psu\12272345.npy')
        ]

        c1_seeds = [
            np.load(r'..\record\seed321_psu\12280926.npy'),
            np.load(r'..\record\seed4_psu\12280936.npy'),
            np.load(r'..\record\seed5_psu\12281012.npy')
        ]

        d1_seeds = [
            np.load(r'..\record\seed321_psu\12281046.npy'),
            np.load(r'..\record\seed4_psu\01031346.npy'),
            np.load(r'..\record\seed5_psu\12281026.npy')
        ]



        e1_seeds = [
            np.load(r'..\record\seed321_FLDP\fashion-mnist_adsq0_KD0_sq2.0_alpha0.3_epsi6.0_num20_seed321.npy'),
            np.load(r'..\record\seed4_FLDP\fashion-mnist_adsq0_KD0_sq2.0_alpha0.3_epsi6.0_num20_seed4.npy'),
            np.load(r'..\record\seed5_FLDP\fashion-mnist_adsq0_KD0_sq2.0_alpha0.3_epsi6.0_num20_seed5.npy')
        ]

        f1_seeds = [
            np.load(r'..\record\seed321_psu\01030144.npy'),
            np.load(r'..\record\seed4_psu\12272223.npy'),
            np.load(r'..\record\seed5_psu\12272150.npy')
        ]


        # 时间数据
        a2_seeds = [
            np.load(r'..\record\seed321_psu\12272245_time.npy'),
            np.load(r'..\record\seed4_psu\12272316_time.npy'),
            np.load(r'..\record\seed5_psu\12272328_time.npy')
        ]

        b2_seeds = [
            np.load(r'..\record\seed321_psu\12280906_time.npy'),
            np.load(r'..\record\seed4_psu\12280846_time.npy'),
            np.load(r'..\record\seed5_psu\12272345_time.npy')
        ]

        c2_seeds = [
            np.load(r'..\record\seed321_psu\12280926_time.npy'),
            np.load(r'..\record\seed4_psu\12280936_time.npy'),
            np.load(r'..\record\seed5_psu\12281012_time.npy')
        ]

        d2_seeds = [
            np.load(r'..\record\seed321_psu\12281046_time.npy'),
            np.load(r'..\record\seed4_psu\01031346_time.npy'),
            np.load(r'..\record\seed5_psu\12281026_time.npy')
        ]

        e2_seeds = [
            np.load(r'..\record\seed321_FLDP\fashion-mnist_adsq0_KD0_sq2.0_alpha0.3_epsi6.0_num20_seed321_time.npy'),
            np.load(r'..\record\seed4_FLDP\fashion-mnist_adsq0_KD0_sq2.0_alpha0.3_epsi6.0_num20_seed4_time.npy'),
            np.load(r'..\record\seed5_FLDP\fashion-mnist_adsq0_KD0_sq2.0_alpha0.3_epsi6.0_num20_seed5_time.npy')
        ]

        f2_seeds = [
            np.load(r'..\record\seed321_psu\01030144_time.npy'),
            np.load(r'..\record\seed4_psu\12272223_time.npy'),
            np.load(r'..\record\seed5_psu\12272150_time.npy')
        ]

        # 参数设置
        x = -2
        y = 11
        step = 3
        m = 20
    else:
        a1_seeds = [
            np.load(r'..\record\seed123_psu\12291143.npy'),
            np.load(r'..\record\seed1_psu\12291205.npy'),
            np.load(r'..\record\seed2_psu\12291320.npy')
        ]

        b1_seeds = [
            np.load(r'..\record\seed123_psu\12250907.npy'),
            np.load(r'..\record\seed1_psu\12250922.npy'),
            np.load(r'..\record\seed2_psu\12250938.npy')
        ]

        c1_seeds = [
            np.load(r'..\record\seed123_psu\12251024.npy'),
            np.load(r'..\record\seed1_psu\12251009.npy'),
            np.load(r'..\record\seed2_psu\12250953.npy')
        ]

        d1_seeds = [
            np.load(r'..\record\seed123_psu\12292301.npy'),
            np.load(r'..\record\seed1_psu\12292246.npy'),
            np.load(r'..\record\seed2_psu\12292230.npy')
        ]
        e1_seeds = [
            np.load(r'..\record\seed123_FLDP\cifar_adsq0_KD0_sq2.0_alpha0.3_epsi10.0_num20_seed123.npy'),
            np.load(r'..\record\seed1_FLDP\cifar_adsq0_KD0_sq2.0_alpha0.3_epsi10.0_num20_seed1.npy'),
            np.load(r'..\record\seed2_FLDP\cifar_adsq0_KD0_sq2.0_alpha0.3_epsi10.0_num20_seed2.npy')
        ]

        f1_seeds = [
            np.load(r'..\record\seed123_psu\12242345.npy'),
            np.load(r'..\record\seed1_psu\12250008.npy'),
            np.load(r'..\record\seed2_psu\12250516.npy')
        ]

        # 时间数据
        a2_seeds = [
            np.load(r'..\record\seed123_psu\12291143_time.npy'),
            np.load(r'..\record\seed1_psu\12291205_time.npy'),
            np.load(r'..\record\seed2_psu\12291320_time.npy')
        ]

        b2_seeds = [
            np.load(r'..\record\seed123_psu\12250907_time.npy'),
            np.load(r'..\record\seed1_psu\12250922_time.npy'),
            np.load(r'..\record\seed2_psu\12250938_time.npy')
        ]

        c2_seeds = [
            np.load(r'..\record\seed123_psu\12251024_time.npy'),
            np.load(r'..\record\seed1_psu\12251009_time.npy'),
            np.load(r'..\record\seed2_psu\12250953_time.npy')
        ]

        d2_seeds = [
            np.load(r'..\record\seed123_psu\12292301_time.npy'),
            np.load(r'..\record\seed1_psu\12292246_time.npy'),
            np.load(r'..\record\seed2_psu\12292230_time.npy')
        ]

        e2_seeds = [
            np.load(r'..\record\seed123_FLDP\cifar_adsq0_KD0_sq2.0_alpha0.3_epsi10.0_num20_seed123_time.npy'),
            np.load(r'..\record\seed1_FLDP\cifar_adsq0_KD0_sq2.0_alpha0.3_epsi10.0_num20_seed1_time.npy'),
            np.load(r'..\record\seed2_FLDP\cifar_adsq0_KD0_sq2.0_alpha0.3_epsi10.0_num20_seed2_time.npy')
        ]

        f2_seeds = [
            np.load(r'..\record\seed123_psu\12242345_time.npy'),
            np.load(r'..\record\seed1_psu\12250008_time.npy'),
            np.load(r'..\record\seed2_psu\12250516_time.npy')
        ]

        # 参数设置
        x = -2
        y = 11
        step = 5
        m = 20

    # 处理所有种子数据
    processed_data = {}

    # 为每种算法处理所有种子
    for algo_name, seeds_data, time_data in [
        ('a', a1_seeds, a2_seeds),
        ('b', b1_seeds, b2_seeds),
        ('c', c1_seeds, c2_seeds),
        ('d', d1_seeds, d2_seeds),
        ('e', e1_seeds, e2_seeds),
        ('f', f1_seeds, f2_seeds)
    ]:
        # 处理每个种子的数据
        processed_results = []
        processed_times = []

        for i in range(len(seeds_data)):
            # 处理准确率数据
            proc_result = process_single_data(seeds_data[i], x, y, step, m)
            processed_results.append(proc_result)

            # 处理时间数据
            proc_time = process_time_data(time_data[i], y, step, m)
            processed_times.append(proc_time)

        # 将列表转换为numpy数组便于计算
        processed_results = np.array(processed_results)  # 形状: (3, y)
        processed_times = np.array(processed_times)  # 形状: (3, y)

        # 计算时间平均值（假设时间在不同种子间变化不大）
        mean_time = np.mean(processed_times, axis=0)

        # 保存处理后的数据
        processed_data[algo_name] = {
            'all_results': processed_results,  # 所有种子的结果
            'mean_results': np.mean(processed_results, axis=0),  # 平均值
            'std_results': np.std(processed_results, axis=0),  # 标准差
            'min_results': np.min(processed_results, axis=0),  # 最小值
            'max_results': np.max(processed_results, axis=0),  # 最大值
            'mean_time': mean_time,  # 平均时间
            'time_std': np.std(processed_times, axis=0)  # 时间标准差
        }

    # 平滑处理
    window_length = 7
    poly_order = 3

    # 对每个算法的平均值进行平滑
    for algo_name in ['a', 'b', 'c', 'd','e','f']:
        mean_results = processed_data[algo_name]['mean_results']
        processed_data[algo_name]['smooth_mean'] = savgol_filter(
            mean_results, window_length, poly_order
        )

        # 对每个种子的数据也进行平滑（用于计算平滑后的标准差）
        smooth_all = []
        for seed_result in processed_data[algo_name]['all_results']:
            smooth_all.append(savgol_filter(seed_result, window_length, poly_order))

        smooth_all = np.array(smooth_all)
        processed_data[algo_name]['smooth_std'] = np.std(smooth_all, axis=0)
        processed_data[algo_name]['smooth_min'] = np.min(smooth_all, axis=0)
        processed_data[algo_name]['smooth_max'] = np.max(smooth_all, axis=0)

    # 绘制图表
    plt.figure(figsize=(8, 6) )
    plt.grid(True, alpha=0.3)

    # 颜色和标记设置
    algo_configs = [
        ('a', 'FLDQ', 'b', 'd'),
        # ('b', 'AdaDQ', 'r', 'o'),
        # ('c', 'FLDQ-KD', 'y', 'p'),
        ('d', 'AdaDQ-KD', 'g', 's'),
        ('e', 'FLDP', 'orange', 'p'),
        # ('f', 'FLDP-KD', 'purple', 's')
    ]

    # 绘制每个算法的曲线和阴影
    for algo_key, label, color, marker in algo_configs:
        data = processed_data[algo_key]
        mean_time = data['mean_time']
        smooth_mean = data['smooth_mean']
        smooth_std = data['smooth_std']

        # 绘制平均值曲线
        plt.plot(mean_time, smooth_mean,
                 label=label,
                 color=color,
                 marker=marker,
                 linestyle='-',
                 markerfacecolor='none',
                 markersize=6,
                 linewidth=2)

        # 添加阴影区域（使用标准差）
        plt.fill_between(mean_time,
                         smooth_mean - smooth_std,
                         smooth_mean + smooth_std,
                         alpha=0.2,
                         color=color)
                        # label=f'{label} (±1 STD)' if algo_key == 'a' else "")  # 只为一个算法添加图例

        # 或者使用极值范围（如果标准差太小）
        # min_vals = data['smooth_min']
        # max_vals = data['smooth_max']
        # plt.fill_between(mean_time, min_vals, max_vals,
        #                  alpha=0.15, color=color)

    # 设置图表属性
    plt.xlabel('Training Time(s)', fontsize=12)
    plt.ylabel('Test Accuracy(%)', fontsize=12)
    # plt.title('Comparison of Algorithms with Random Seed Variations\n(Shaded areas show ±1 standard deviation across 3 random seeds)',fontsize=11, pad=10)
    plt.legend(loc='lower right', fontsize=10)

    # 添加网格
    plt.grid(True, linestyle='--', alpha=0.5)

    # 设置坐标轴范围
    plt.xlim(left=0)

    # 调整布局
    plt.tight_layout()

    plt.savefig(r'..\record\CIFAR_algo_0.1_new.pdf',format='pdf',dpi=300, bbox_inches='tight')

    # 显示图表
    plt.show()

    # # 打印统计信息
    # print("\n=== 最终性能统计（三次随机种子） ===")
    # print(f"{'算法':<12} {'平均值(%)':<10} {'标准差':<10} {'最小值(%)':<12} {'最大值(%)':<12}")
    # print("-" * 60)
    #
    # for algo_key, label, _, _ in algo_configs:
    #     data = processed_data[algo_key]
    #     final_mean = data['smooth_mean'][-1]
    #     final_std = data['smooth_std'][-1]
    #     final_min = data['smooth_min'][-1]
    #     final_max = data['smooth_max'][-1]
    #
    #     print(f"{label:<12} {final_mean:<10.2f} {final_std:<10.4f} "
    #           f"{final_min:<12.2f} {final_max:<12.2f}")