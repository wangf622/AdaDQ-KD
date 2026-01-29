from math import gamma
from random import random

import numpy as np
from matplotlib import pyplot as plt

a1 = np.load(
    r'F:\True BS\adapative noise\record\seed123\topk(grad)+dithering.npy')
b1 = np.load(
    r'F:\True BS\adapative noise\record\seed123\topk(grad)+dp.npy')
# c1 = np.load(
#   r'r'F:\True BS\sparse_dithering_r\record\seed123\base.npy')
d1 = np.load(
    r'F:\True BS\adapative noise\record\seed123\normal_dp.npy')
e1 = np.load(
    r'F:\True BS\adapative noise\record\seed123\normal_dithering.npy')


def max2(x):
    y = []
    y.append(x[0])
    z = [1]
    zn = 2
    for i in range(1, len(x)):
        if y[-1] < x[i] and x[i] < x[-2]:
            y.append(x[i])
            z.append(zn)
        zn += 1
    z = np.array(z)
    return y, z

a1, xa = max2(a1)
b1, xb = max2(b1)
d1, xd = max2(d1)
e1, xe = max2(e1)

# 前置参数
seed = 123
random.seed(seed)
np.random.seed(seed)

m = 11689512
sigma = 1.938  # ep取的2.5

C = 10
v1 = gamma(shape=1.5, scale=0.5, size=100)
v = np.mean(v1)
# print(v)
delta = 2 * sigma * np.sqrt(v) * 2 * C / 64
r = 0.1

ca = r * m * np.log2(2 * np.round(C / delta + 1)) + (1 - r) * m
cb = 32 * m * r + (1 - r) * m
cd = 32 * m
ce = m * np.log2(2 * np.round(C / delta + 1))
print(ca, cb, cd, ce)

# xxx = np.arange(0, y, 1)*step
xxx = np.arange(0, 51, 1)

k = []
for i in xd:
    k.append(float(i) * 374064384)
k = np.array(k)
# print(k)

ca = 15572684.0
cb = 47927000.0
cd = 374064384.0
ce = 50521230.0

# plot loss curve
plt.figure()
plt.grid()
# label='$\epsilon$=3'
plt.plot(a1, xa * ca, label='P2CEFL', color='b', ls="-")
plt.plot(b1, xb * cb, label='TopK-DPFL', color='r', ls="--")
# plt.plot(yvalsc, xxx, 'r', label='dithering(grad+noise)',color='g')
plt.plot(d1, k, label='DP-FL', color='y', ls=":")
plt.plot(e1, xe * ce, label='FLDQ', color='k', ls="-.")

plt.yscale('log')
yloc = [1e7, 1e8, 1e9, 1e10]
ytext = ['10$^{7}$', '10$^{8}$', '10$^{9}$', '10$^{10}$']
plt.yticks(yloc, ytext)

plt.xlabel('Test Accuracy(%)', fontsize=12)
plt.ylabel('Communication Bits', fontsize=12)
plt.legend(loc=4)
# plt.show()
# plt.savefig(r'F:\True BS\adapative noise\tex\pic2\cniidbit.png', figsize=(8,6), dpi=750, bbox_inches='tight')

