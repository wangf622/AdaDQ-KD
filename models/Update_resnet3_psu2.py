#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6
import math
import time

import torch
from torch import nn, autograd
from utils.dp_mechanism import cal_sensitivity, cal_sensitivity_b, Laplace, Gaussian_Simple, Gaussian_MA
from torch.utils.data import DataLoader, Dataset
import numpy as np
import random
from sklearn import metrics
from numpy.random import gamma, uniform
import torch.nn.functional as F

class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return image, label

class FeatureExtractor:
    def __init__(self):
        self.features = []

    def __call__(self, module, module_in, module_out):
        self.features.append(module_out)

    def clear(self):
        self.features = []

class LocalUpdateDP(object):
    def __init__(self, args, dataset=None, idxs=None):
        self.args = args
        self.loss_func = nn.CrossEntropyLoss()
        self.idxs_sample = np.random.choice(list(idxs), int(self.args.dp_sample * len(idxs)), replace=False)
        self.ldr_train = DataLoader(DatasetSplit(dataset, self.idxs_sample), batch_size=len(self.idxs_sample), shuffle=True)
        #self.ldr_train = DataLoader(DatasetSplit(dataset, self.idxs_sample), batch_size=args.batch, shuffle=True)
        self.idxs = idxs
        self.times = self.args.epochs * self.args.frac
        self.lr = args.lr
        self.noise_scale = self.calculate_noise_scale()

        self.dataset = dataset
        self.picnum = len(idxs)


    def calculate_noise_scale(self):
        if self.args.dp_mechanism == 'Laplace':
            epsilon_single_query = self.args.dp_epsilon / self.times
            return Laplace(epsilon=epsilon_single_query)
        elif self.args.dp_mechanism == 'Gaussian' or self.args.dithering != 'no':
            epsilon_single_query = self.args.dp_epsilon / self.times
            delta_single_query = self.args.dp_delta / self.times
            return Gaussian_Simple(epsilon=epsilon_single_query, delta=delta_single_query)
        elif self.args.dp_mechanism == 'MA':
            return Gaussian_MA(epsilon=self.args.dp_epsilon, delta=self.args.dp_delta, q=self.args.dp_sample, epoch=self.times)

    def train(self, net, epoch, err, ju, blk, sq, teacher_model):
        net.train()
        # train and update
        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.01,
                                     amsgrad=False)
        #optimizer = torch.optim.SGD(net.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=self.args.lr_decay)

        loss_client = 0

        new_train = np.random.choice(list(self.idxs), self.args.batch, replace=True)
        dataset = self.dataset
        KK = DataLoader(DatasetSplit(dataset, new_train), batch_size=len(new_train),shuffle=True)

        if(self.args.KD == 1):

            teacher_model.eval()

            teacher_extractor = FeatureExtractor()
            student_extractor = FeatureExtractor()
            if self.args.dataset == 'cifar':
                teacher_layers = [teacher_model.layer1[1], teacher_model.layer2[1], teacher_model.layer3[1]]
                student_layers = [net.layer1[1], net.layer2[1], net.layer3[1]]

            elif self.args.dataset == 'fashion-mnist':
                teacher_layers = [teacher_model.layer2, teacher_model.layer3,teacher_model.layer4]
                student_layers = [net.layer2, net.layer3, net.layer4]
                # teacher_layers = [teacher_model.layer2[-1].relu, teacher_model.layer3[-1].relu,
                #                   teacher_model.layer4[-1].relu]
                # student_layers = [net.layer2[-1].relu, net.layer3[-1].relu, net.layer4[-1].relu]
            for layer in teacher_layers:
                layer.register_forward_hook(teacher_extractor)
            for layer in student_layers:
                layer.register_forward_hook(student_extractor)
        for batch_id, batch in enumerate(KK):
            data, target = batch
            if torch.cuda.is_available():
                data = data.cuda()
                target = target.cuda()
            if (self.args.KD == 1):
                teacher_extractor.clear()
                student_extractor.clear()

            optimizer.zero_grad()
            student_logits = net(data)
            if (self.args.KD == 1):
                with torch.no_grad():
                    teacher_logits = teacher_model(data)
                if self.args.dataset == 'cifar':
                    f_loss = (
                            0.5 * self.feature_distillation_loss(student_extractor.features[0],
                                                                 teacher_extractor.features[0]) +
                            0.3 * self.feature_distillation_loss(student_extractor.features[1],
                                                                 teacher_extractor.features[1]) +
                            0.2 * self.feature_distillation_loss(student_extractor.features[2],
                                                                 teacher_extractor.features[2])
                    )
                    # Log Hint Loss
                    loss =  f_loss + 0.5 * torch.nn.functional.cross_entropy(student_logits, target)
                elif self.args.dataset == 'fashion-mnist':     # 更注重深层特征
                    f_loss = (
                            0.2 * self.feature_distillation_loss(student_extractor.features[0],
                                                                 teacher_extractor.features[0]) +
                            0.3 * self.feature_distillation_loss(student_extractor.features[1],
                                                                 teacher_extractor.features[1]) +
                            0.5 * self.feature_distillation_loss(student_extractor.features[2],
                                                                 teacher_extractor.features[2])
                    )

                    loss = f_loss + 0.5 * torch.nn.functional.cross_entropy(student_logits, target)
                loss.backward()

            else:
                loss = torch.nn.functional.cross_entropy(student_logits, target)  # 计算损失函数cross_entropy交叉熵误差
                loss.backward()

            if self.args.if_clip == 'yes':

                idx = 0
                gn1 = []
                for param in net.parameters():
                    x = param.grad
                    # print(x.shape)
                    y = x.norm(2).cpu().detach().numpy()
                    if type==5:
                        if y >= self.args.dp_clip[idx]:
                            a = self.args.dp_clip[idx] / y
                            g_new = torch.mul(x, a)
                            param.grad = g_new.to(param.grad.device).to(param.grad.dtype)
                            gn1.append(g_new.norm(2).cpu().detach().numpy())
                        else:
                            gn1.append(y)
                        idx += 1

                        gn2 = np.array(gn1)
                        # gn = np.mean(gn2)
                        n = len(blk)
                        # print(n)
                        # blk
                        m = []
                        for i in range(n):
                            s = []
                            for j in blk[i]:
                                s.append(gn2[j])
                            s = np.array(s)
                            m.append(np.mean(s))
                        gn = np.array(m)
                    if type==4:
                        if y >= self.args.dp_clip:
                            a = self.args.dp_clip / y
                            g_new = torch.mul(x, a)
                            param.grad = g_new.to(param.grad.device).to(param.grad.dtype)
                        gn = 0
            else:
                gn = 0

            # sparse项是自己添加的
            if self.args.sparse == 'topk':
                if epoch > ju:

                    eridx = 0
                    for param in net.parameters():
                        y = param.grad
                        er = np.array(err[eridx])
                        a3 = y.cpu() + er
                        # a3 *= 0
                        eridx += 1
                        # for param in net.parameters():
                        param.grad = a3.to(param.grad.device).to(param.grad.dtype)

                    ee = self.top_k(net)
                else:
                    ee = self.top_k(net)
            else:
                ee = 0

            nsq = sq
            clean_grads = []
            for param in net.parameters():
                if param.grad is not None:
                    clean_grads.append(param.grad.detach().clone())
            if self.args.dp_mechanism != 'no_dp':
                if self.args.dithering == 'noise':
                    self.dithering(net, nsq)
                else:
                    self.add_noise(net)

            noisy_grads = []
            for param in net.parameters():
                if param.grad is not None:
                    noisy_grads.append(param.grad.detach().clone())

            optimizer.step()
            scheduler.step()

            loss_client = loss.item()
            self.lr = scheduler.get_last_lr()[0]

        # return net.state_dict(), loss_client, ee,gn
        return net.state_dict(), loss_client, ee

    def top_k(self, net):
        r = self.args.r_sparse
        eridx = 0
        shi = []
        for param in net.parameters():
            k = param.shape
            shi.append(np.zeros(shape=k))
        error = shi
        for param in net.parameters():
            x = param.grad  # 纯为了方便，后面简记为x
            d = torch.numel(x)  # 维度，用元素数是否合适存疑
            k = x.shape
            d2 = int(r * d)
            d3 = np.clip(d2,1,999999999999)

            x1 = torch.abs(x)
            x2 = x1.reshape(-1)
            value, index = x2.topk(d3)
            x3 = x2 - x2[index[-1]] + 1e-10
            x4 = torch.sign(x3)
            x5 = (x4 + 1) / 2
            x6 = x5.reshape(shape=k)

            # print(param.grad_sample.shape) #600*param.grad
            # print(x.shape)
            # print(param.grad_sample[599].shape)

            x7 = torch.mul(x, x6)
            er = (x - x7)
            error[eridx] = np.array(er.cpu())
            eridx += 1

            param.grad = x7
        return error

    def add_noise(self, net):
        #sensitivity = cal_sensitivity(self.lr, self.args.dp_clip, len(self.idxs_sample))
        sensitivity = 2 * self.args.dp_clip / len(self.idxs_sample)
        noise_scale = self.noise_scale * self.args.scale
        sigma = sensitivity * noise_scale

        for param in net.parameters():
            a1 = param.grad
            n = np.random.normal(loc=0, scale=sigma, size=param.grad.shape)
            a3 = a1.cpu() + n
            param.grad = (a3).to(param.grad.dtype).to(param.grad.device)
    # 新增dithering(UK)
    def dithering(self, net, nsq):
        # 计算必要参数
        #sensitivity = cal_sensitivity(self.lr, self.args.dp_clip, len(self.idxs_sample))

        sigma = []
        l = len(self.args.dp_clip)
        for i in range(l):
            sensitivity = 2 * self.args.dp_clip[i] / len(self.idxs_sample)  # 注意，此处修改了，不再乘学习率，并且除以的不是self.args.batch而是总数！！！！！！
            noise_scale = self.noise_scale * self.args.scale
            #print(self.args.scale)
            sigma.append(sensitivity * noise_scale)

        idx = 0
        #sq = self.args.sq # 加入一个量化层级变量
        sq = nsq  # 加入一个量化层级变量
        for param in net.parameters():
            a1 = param.grad
            v = gamma(shape=1.5, scale=0.5, size=param.grad.shape)
            #delta = 2 * sigma[idx] * np.sqrt(v) / sq / sq  原来错
            delta = 2 * sigma[idx] * np.sqrt(v) / sq
            u = uniform(low=-delta / 2, high=delta / 2, size=param.grad.shape)
            # a1 = param.grad.cpu()
            # a2 = torch.round((a1.cpu() / sq + u) / delta - 0.5)  原来错
            # a3 = ( a2 * delta + delta/2 - u ) * sq    # 这是原来错的地方
            a2 = torch.round((a1.cpu() + u) / delta - 0.5)
            a3 = (a2 * delta + delta / 2 - u)
            param.grad = (a3).to(param.grad.dtype).to(param.grad.device)
            idx += 1

    def feature_distillation_loss(self,student_feats, teacher_feats):
        loss = 0.0
        for s_feat, t_feat in zip(student_feats, teacher_feats):
            # 确保空间尺寸一致（必要时调整）
            s_feat = F.adaptive_avg_pool2d(s_feat, t_feat.shape[-2:])

            # 确保通道维度一致（如果不一致，可以通过线性映射调整）
            if s_feat.shape[1] != t_feat.shape[1]:
                s_feat = nn.Conv2d(s_feat.shape[1], t_feat.shape[1], kernel_size=1)(s_feat)

            # 计算特征蒸馏损失（MSE）
            loss += nn.MSELoss()(s_feat, t_feat.detach())
        return loss

class LocalUpdateDPSerial(LocalUpdateDP):
    def __init__(self, args, dataset=None, idxs=None):
        super().__init__(args, dataset, idxs)

    def train(self, net, epoch, err, ju):
        print('warning')
        print('warning')
        print('warning')
        net.train()
        # train and update
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0,
                                     amsgrad=False)
        #optimizer = torch.optim.SGD(net.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=self.args.lr_decay)

        losses = 0

        new_train = np.random.choice(list(self.idxs), self.args.batch, replace=False)
        dataset = self.dataset
        KK = DataLoader(DatasetSplit(dataset, new_train), batch_size=len(new_train),
                        shuffle=True)


        for images, labels in KK:
        #for images, labels in self.ldr_train:
            net.zero_grad()
            index = int(len(images) / self.args.serial_bs)
            total_grads = [torch.zeros(size=param.shape).to(self.args.device) for param in net.parameters()]
            for i in range(0, index + 1):
                net.zero_grad()
                start = i * self.args.serial_bs
                end = (i+1) * self.args.serial_bs if (i+1) * self.args.serial_bs < len(images) else len(images)
                # print(end - start)
                if start == end:
                    break
                image_serial_batch, labels_serial_batch \
                    = images[start:end].to(self.args.device), labels[start:end].to(self.args.device)
                log_probs = net(image_serial_batch)
                loss = self.loss_func(log_probs, labels_serial_batch)
                loss.backward()


            # clip_easy_adap
            if self.args.if_clip == 'yes':
                idx = 0
                for param in net.parameters():
                    x = param.grad
                    #print(x.shape)
                    y = x.norm(2).cpu().detach().numpy()
                    if y >= self.args.dp_clip[idx]:
                        a = self.args.dp_clip[idx] / y
                        g_new = torch.mul(x, a)
                        param.grad = g_new.to(param.grad.device).to(param.grad.dtype)
                    idx += 1

            # sparse项是自己添加的
            if self.args.sparse == 'topk':
                #if epoch > ju:
                if err != 0:
                    eridx = 0
                    for param in net.parameters():
                        y = param.grad
                        er = np.array(err[eridx])
                        a3 = y.cpu() + er
                        # a3 *= 0
                        eridx += 1
                        # for param in net.parameters():
                        param.grad = a3.to(param.grad.device).to(param.grad.dtype)

                    ee = self.top_k(net)
                else:
                    ee = self.top_k(net)
            else:
                ee = 0


            # add noises to parameters（注意是加到参数的，未必匹配）
            if self.args.dp_mechanism != 'no_dp':
                if self.args.dithering == 'noise':
                    self.dithering(net)
                else:
                    self.add_noise(net)


            grads = [param.grad.detach().clone() for param in net.parameters()]
            for idx, grad in enumerate(grads):
                total_grads[idx] += torch.mul(torch.div((end - start), len(images)), grad)
            losses += loss.item() * (end - start)


            for i, param in enumerate(net.parameters()):
                param.grad = total_grads[i]

            optimizer.step()
            scheduler.step()

            #self.lr = scheduler.get_last_lr()[0]

        return net.state_dict(), losses / len(self.idxs_sample), ee
