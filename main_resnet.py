#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.12
import pickle
# from keras.src.backend.jax.numpy import append
from srsly.msgpack import epoch

import random
import time

import matplotlib
# matplotlib.use('Agg')
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import copy
import numpy as np
from torchvision import datasets, transforms
import torch
import os

from utils.sampling import mnist_iid, mnist_noniid, cifar_iid, cifar_noniid, dirichlet_split_noniid
from utils.options import args_parser
from models.Update_resnet3_psu2 import LocalUpdateDP
from models.Nets2 import CNNMnist, CNNCifar
from models.Fed import FedAvg, FedWeightAvg
from models.test import test_img
from utils.dataset import FEMNIST, ShakeSpeare
from opacus.grad_sample import GradSampleModule
from torchvision import models
import time
from numpy.random import gamma, uniform


if __name__ == '__main__':
    # parse args
    args = args_parser()
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    args.serial = False
    args.serial_bs = 64

    args.lr = 0.0015
    args.frac = 1
    args.batch = 64

    sep = 0   # 是否分别输出t通t算
    type = 1
    args.sq = 2.0
    args.num_users = 20
    heter_influence = 1

    print(args.num_users)
    if type==1:
        if args.dataset == 'fashion-mnist':
            args.dp_clip = 10.0
            blk1 = [61, 58, 59, ]
            blk2 = [53, 50, 14, 52, 44, 2, 8, 29, 49, 56, 47, 35, 38, 11, 26, 13, 23, 20, 43, 41, 37, 5, 22, 32, 7, 10,
                    17, 34, 28, 55, 4, 46, 25, 31, 19, 40, 16, ]
            blk3 = [36, 1, 60, 51, 21, 12, 9, 6, 3, 42, 48, 27, 15, 24, 45, 18, 54, 33, 39, 30, 57, ]
            blk4 = [0, ]
            blk = [blk1, blk2, blk3, blk4]

        if args.dataset == 'cifar':
            args.dp_clip = 4.0
            blk1 = [61, 58, 59, ]
            blk2 = [53, 50, 14, 52, 44, 2, 8, 29, 49, 56, 47, 35, 38, 11, 26, 13, 23, 20, 43, 41, 37, 5, 22, 32, 7, 10,
                    17, 34, 28, 55, 4, 46, 25, 31, 19, 40, 16, ]
            blk3 = [36, 1, 60, 51, 21, 12, 9, 6, 3, 42, 48, 27, 15, 24, 45, 18, 54, 33, 39, 30, 57, 0, ]
            blk = [blk1, blk2, blk3]

    if type==2:
        if args.dataset == 'fashion-mnist':
            args.dp_clip = [10.0]*62     # 8 or 10 是由模型层数决定的
            blk1 = [61,58,59,]
            blk2 = [53,50,14,52,44,2,8,29,49,56,47,35,38,11,26,13,23,20,43,41,37,5,22,32,7,10,17,34,28,55,4,46,25,31,19,40,16,]
            blk3 = [36,1,60,51,21,12,9,6,3,42,48,27,15,24,45,18,54,33,39,30,57,]
            blk4 = [0,]
            blk = [blk1,blk2,blk3,blk4]
            for i in blk1:
                args.dp_clip[i] = 10.0
            for i in blk2:
                args.dp_clip[i] = 10.0
            for i in blk3:
                args.dp_clip[i] = 10.0
            for i in blk4:
                args.dp_clip[i] = 10.0
            #print(args.dp_clip)

        if args.dataset == 'cifar':
            args.dp_clip = [4.0]*62     # 8 or 10 是由模型层数决定的
            blk1 = [61,58,59,]
            blk2 = [53,50,14,52,44,2,8,29,49,56,47,35,38,11,26,13,23,20,43,41,37,5,22,32,7,10,17,34,28,55,4,46,25,31,19,40,16,]
            blk3 = [36,1,60,51,21,12,9,6,3,42,48,27,15,24,45,18,54,33,39,30,57,0,]
            blk = [blk1,blk2,blk3]
            for i in blk1:
                args.dp_clip[i] = 4.0
            for i in blk2:
                args.dp_clip[i] = 4.0
            for i in blk3:
                args.dp_clip[i] = 4.0

    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')
    dict_users = {}
    dataset_train, dataset_test = None, None

    # load dataset and split users
    if args.dataset == 'mnist':
        trans_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        dataset_train = datasets.MNIST('./data/mnist/', train=True, download=True, transform=trans_mnist)
        dataset_test = datasets.MNIST('./data/mnist/', train=False, download=True, transform=trans_mnist)
        args.num_channels = 1
        # sample users
        if args.iid:
            dict_users = mnist_iid(dataset_train, args.num_users)
            print('iid')
        else:
            dict_users = mnist_noniid(dataset_train, args.num_users)
            print('niid')
    elif args.dataset == 'cifar':
        #trans_cifar = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        args.num_channels = 3
        trans_cifar_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        trans_cifar_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        dataset_train = datasets.CIFAR10('./data/cifar', train=True, download=True, transform=trans_cifar_train)
        dataset_test = datasets.CIFAR10('./data/cifar', train=False, download=True, transform=trans_cifar_test)
        if args.iid:
            dict_users = cifar_iid(dataset_train, args.num_users)
            print('iid')
        else:
            #dict_users = cifar_noniid(dataset_train, args.num_users)
            dict_users = dirichlet_split_noniid(train=dataset_train, test=dataset_test, alpha=args.alpha, n_clients=args.num_users)
            print('niid')
            #visiualize.visualize_distribution(dataset_train, dict_users, args.num_users, num_classes=10)

    elif args.dataset == 'fashion-mnist':
        #'''
        tf = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), ),
        ])

        dataset_train = datasets.FashionMNIST('./data/fashion-mnist', train=True, download=True, transform=tf)
        dataset_test = datasets.FashionMNIST('./data/fashion-mnist', train=False, transform=tf)

        if args.iid:
            dict_users = mnist_iid(dataset_train, args.num_users)
            print('iid')
        else:
            #dict_users = mnist_noniid(dataset_train, args.num_users)
            dict_users = dirichlet_split_noniid(train=dataset_train, test=dataset_test, alpha=args.alpha, n_clients=args.num_users)
            print('niid')
    img_size = dataset_train[0][0].shape

    net_glob = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)


    if type == 1:
        # normal_dp
        args.sparse = 'no'
        args.dithering = 'no'
        args.if_clip = 'yes'
        args.r_sparse = 1.0

    elif type == 2:
        # normal_dithering
        args.sparse = 'no'
        args.dithering = 'noise'
        args.if_clip = 'yes'
        args.r_sparse = 1.0   # 为了计算时间方便新加


    # use opacus to wrap model to clip per sample gradient
    # print(net_glob)
    net_glob.train()

    # copy weights
    w_glob = net_glob.state_dict()
    all_clients = list(range(args.num_users))

    # training
    acc_test = []
    if args.serial:
        clients = [LocalUpdateDPSerial(args=args, dataset=dataset_train, idxs=dict_users[i]) for i in range(args.num_users)]
    else:
        clients = [LocalUpdateDP(args=args, dataset=dataset_train, idxs=dict_users[i]) for i in range(args.num_users)]
    m, loop_index = max(int(args.frac * args.num_users), 1), int(1 / args.frac)



    error = {}
    server_metrics = {}
    privacy_consume_history = []

    k = args.num_users
    for i in range(k):
        error[i]=0
    clip_r = False
    num_c = args.num_users * args.frac
    noise_num = 1
    args.decay = 0.016

    R_trans0 = np.load(r'.\record\env\R_trans.npy',allow_pickle=1)
    fk0 = np.load(r'.\record\env\fk.npy',allow_pickle=1)

    R_trans = R_trans0.item()
    fk = fk0.item()
    R10 = np.load(r'.\record\env\R1.npy', allow_pickle=1)
    f10 = np.load(r'.\record\env\f1.npy', allow_pickle=1)
    R1 = R10.item()
    f1 = f10.item()

    P = 11.7   # Resnet-18的参数量
    ep = args.dp_epsilon / (args.epochs * args.frac)
    dta = args.dp_delta / (args.epochs * args.frac)
    R_old = {}
    # sigma = 2.4224  # ep=2算出来的
    if type == 4:
        sigma = np.sqrt(2 * np.log(1.25 / dta)) / ep * 2 * args.dp_clip / args.batch
    if type ==5:
        sigma = np.sqrt(2 * np.log(1.25 / dta)) / ep * 2 * args.dp_clip[0] / args.batch


    v = 0.5 * 0.75
    delta = 2 * sigma * np.sqrt(v)

    args.sq_step = 0.25
    sq = {}
    list_of_sq=[]
    for i in range(k):
        sq[i] = args.sq
    args.frac2 = 0.5


    # 训练时间初始化变量
    t_comp = {}
    for i in range(k):
        t_comp[i] = 0
    T_all_draw = []
    T_tong = {}  # 细节记录，用于trade图和拆分图，按客户端记录其实际通信时间与计算时间（不断刷新，保留最后值，暂认为收敛程度高而可靠）
    T_suan = {}  # 细节记录，用于trade图和拆分图，按客户端记录其实际通信时间与计算时间（不断刷新，保留最后值，暂认为收敛程度高而可靠）
    time_all = 0
    if args.dataset == 'cifar':
        teacher_model = torch.load('./record/env/teachermodel_cifar.npy',weights_only=False)
    elif args.dataset == 'fashion-mnist':
        teacher_model = torch.load('./record/env/teachermodel_fmnist.npy',weights_only=False)
    teacher_model = teacher_model.cuda()

    reverlist=[]
    for iter in range(args.epochs):
        t_start = time.time()
        w_locals, loss_locals, weight_locols = [], [], []

        # round-robin selection
        begin_index = (iter % loop_index) * m
        end_index = begin_index + m
        idxs_users = all_clients[begin_index:end_index]
        jud = loop_index+1
        grad_record = 0
        kk = 0

        Time_E = {}  # 初始化，配合round-robin
        Time = {}
        Time_local_E = {}
        Time_trans_E = {}
        # R_trans = {}
        Bit = {}
        server_metrics[iter] = {}
        gradients_log = {}

        for idx in idxs_users:
            #R_trans[idx] += np.random.normal(loc=0, scale=0.1, size=1)
            R_trans[idx] += R1[idx][iter]
            R_trans[idx] = np.clip(R_trans[idx],5,20)
            #fk[idx] += np.random.normal(loc=0, scale=0.01, size=1)
            fk[idx] += f1[idx][iter]
            fk[idx] = np.clip(fk[idx], 0.5, 1.5)
            T1 = time.time()  # 开始计时
            local = clients[idx]
            # w, loss, e, gn = local.train(net=copy.deepcopy(net_glob).to(args.device), epoch=iter, err=error[idx], ju=jud, blk=blk,sq=sq[idx], teacher_model = teacher_model)
            w, loss, e= local.train(net=copy.deepcopy(net_glob).to(args.device), epoch=iter, err=error[idx],
                                         ju=jud, blk=blk, sq=sq[idx], teacher_model=teacher_model)

            T2 = time.time()  # 结束计时，只记录本地训练时间

            t_local = (T2-T1) / fk[idx]

            #print(t_local)  # 首轮会有误差，但也就这样吧，影响不大
            if iter == 0:
                if idx == 0:
                    t_local = t_local / 3

            t_comp[idx] += t_local
            t_train_E = t_comp[idx] / (iter+1)  # 前N轮的均值作为训练时间，期望值
            t_train = t_local  # 实际时间

            if iter < loop_index:
                R_old[idx] = R_trans[idx]  # 第一，二轮记录传输率R
            R = R_old[idx]
            delta2 = delta * args.scale / sq[idx]
            if type == 1:
                bit = P * args.r_sparse * np.ceil(np.log2(2 * np.round(args.dp_clip / delta2 + 1))) + P * (
                            1 - args.r_sparse)  # 增加稀疏率修正，取整
            if type==2:
                bit = P * args.r_sparse * np.ceil(np.log2(2 * np.round(args.dp_clip[0] / delta2 + 1))) + P * (1-args.r_sparse)  # 增加稀疏率修正，取整

            t_comm_E = bit / R  # 这里记录的是期望时间，用于更新sq，并不实际
            t_comm = bit / R_trans[idx]  # 实际时间
            R_old[idx] = R_trans[idx]  # 刷新旧R

            t_total_E = t_train_E + t_comm_E
            t_total = t_train + t_comm
            Time_E[idx] = t_total_E
            Time_local_E[idx] = t_train_E   # 新加用以后续
            Time_trans_E[idx] = t_comm_E    # 新加用以后续
            Bit[idx] = bit  # 新加用以后续
            #Time[idx] = t_total

            aaa = float(t_train)
            bbb = float(t_comm)
            T_suan[idx] = aaa
            T_tong[idx] = bbb
            Time[idx] = aaa+bbb

            w_locals.append(copy.deepcopy(w))
            loss_locals.append(copy.deepcopy(loss))
            weight_locols.append(len(dict_users[idx]))
            error[idx] = (copy.deepcopy(e))
            # grad_record += copy.deepcopy(gn)

        # 训练（+自适应）之后，开始修整量化区间
        if args.adsq == 1:
            e = sorted(Time_E.items(), key=lambda Time_E: Time_E[1])
            e1 = []
            for i in e:
                e1.append(i[0])
            #print(e1)
            keys = []

            #num_c = args.num_users
            for i in range(int(num_c)):
                if i == int(num_c * args.frac2):
                    standard = e1[i]
                if i > int(num_c * args.frac2):
                    keys.append(e1[i])
            #print(keys)

            for key in keys:
                length = int ( (args.sq - 0.5) / args.sq_step )   # 7，下面代码有特异性，改sq_step要修
                for m2 in range(length):
                    new_c = args.sq - (m2+1) * args.sq_step
                    delta3 = delta * args.scale / new_c
                    #b1 = P * args.r_sparse * np.ceil(np.log2(2 * np.round(args.dp_clip[0] / delta3 + 1))) + P * (1-args.r_sparse)
                    #b2 = P * np.ceil(np.log2(2 * np.round(args.dp_clip[0] / delta3 + 1)))
                    #bit_c = np.min(b1,b2)
                    bit_c = P * args.r_sparse * np.ceil(np.log2(2 * np.round(args.dp_clip[0] / delta3 + 1))) + P * (1-args.r_sparse)
                    if bit_c == Bit[key]:
                        continue
                    else:
                        time_c = Time_local_E[key] + Time_trans_E[key] * bit_c / Bit[key]
                        if time_c <= standard:
                            break
                sq[key] = new_c

        list_of_sq.append(copy.deepcopy(sq))


        # 记录当轮时间
        if iter >= 1:
            #max_value = max(Time.items(), key=lambda item: item[1])
            max_value = float(max(Time.values()))
            time_all += max_value
            T_all_draw.append(time_all)
            #print(T_all_draw)
        else:
            aver = np.mean(list(Time.values()))
            time_all += aver
            T_all_draw.append(time_all)
            # print(T_all_draw)


        # 一轮全局训练结束，后续是服务器工作
        # update global weights
        w_glob = FedWeightAvg(w_locals, weight_locols)
        # copy weight to net_glob
        net_glob.load_state_dict(w_glob)
        # 下句新加，必须，不然报错
        net_glob = net_glob.cuda()

        # print accuracy
        net_glob.eval()
        acc_t, loss_t = test_img(net_glob, dataset_test, args)
        t_end = time.time()
        print("Round {:3d},Testing accuracy: {:.2f},Time:  {:.2f}s".format(iter, acc_t, t_end - t_start))

        acc_test.append(acc_t.item())
        print(time_all)


    rootpath2 = './record'
    if not os.path.exists(rootpath2):
        os.makedirs(rootpath2)
    # print(acc_test)
    os.makedirs(rootpath2 + '/seed' + str(seed) + '_FLDP', exist_ok=True)
    rootpath2 = rootpath2 + '/seed' + str(seed) + '_FLDP'
    print(acc_test)
    # np.save(rootpath2 + '/list_of_sq.npy',np.array(list_of_sq))

    #保存四种算法比较的Npy
    np.save(rootpath2 + '/{}_adsq{}_KD{}_sq{}_alpha{}_epsi{}_num{}_seed{}.npy'.format(args.dataset, args.adsq, args.KD, args.sq, args.alpha, args.dp_epsilon, args.num_users,seed), acc_test)

    # 需要保留画图用的时间
    np.save(rootpath2 + './{}_adsq{}_KD{}_sq{}_alpha{}_epsi{}_num{}_seed{}_time.npy'.format(args.dataset, args.adsq, args.KD, args.sq, args.alpha, args.dp_epsilon, args.num_users,seed), T_all_draw)

    if sep == 1:
        # np.save(rootpath2 + '/t_tong.npy', T_tong)
        # np.save(rootpath2 + '/t_suan.npy', T_suan)
        np.save(rootpath2 + '/{}_adsq{}_KD{}_sq{}_alpha{}_epsi{}_tong_num{}.npy'.format(args.dataset, args.adsq, args.KD,
                                                                                       args.sq, args.alpha,
                                                                                       args.dp_epsilon, args.num_users), T_tong)
        np.save(rootpath2 + '/{}_adsq{}_KD{}_sq{}_alpha{}_epsi{}_suan_num{}.npy'.format(args.dataset, args.adsq, args.KD,
                                                                                       args.sq, args.alpha,
                                                                                       args.dp_epsilon, args.num_users), T_suan)