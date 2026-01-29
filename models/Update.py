#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import torch
from torch import nn, autograd
from utils.dp_mechanism import cal_sensitivity, cal_sensitivity_MA, Laplace, Gaussian_Simple, Gaussian_MA
from torch.utils.data import DataLoader, Dataset
import numpy as np
import random
from sklearn import metrics
from numpy.random import gamma, uniform


class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return image, label


class LocalUpdateDP(object):
    def __init__(self, args, dataset=None, idxs=None):
        self.args = args
        self.loss_func = nn.CrossEntropyLoss()
        self.idxs_sample = np.random.choice(list(idxs), int(self.args.dp_sample * len(idxs)), replace=False)
        #self.idxs_sample = np.random.choice(list(idxs), self.args.batch, replace=False)
        self.ldr_train = DataLoader(DatasetSplit(dataset, self.idxs_sample), batch_size=len(self.idxs_sample),shuffle=True)
        #self.ldr_train = DataLoader(DatasetSplit(dataset, self.idxs_sample), batch_size=self.args.batch,shuffle=True)
        self.idxs = idxs
        self.times = self.args.epochs * self.args.frac
        self.lr = args.lr
        self.noise_scale = self.calculate_noise_scale()

        self.dataset = dataset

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

    def train(self, net):
        net.train()
        optimizer = torch.optim.SGD(net.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=self.args.lr_decay)
        loss_client = 0
        for images, labels in self.ldr_train:
            images, labels = images.to(self.args.device), labels.to(self.args.device)
            net.zero_grad()
            log_probs = net(images)
            loss = self.loss_func(log_probs, labels)
            loss.backward()

            #for param in net.parameters():
            #    print(torch.norm(param.grad))

            # sparse项是自己添加的
            if self.args.sparse == 'topk':
                self.top_k_clip(net)

            # clip
            if self.args.if_clip != 'no':
                if self.args.sparse != 'topk':
                    self.clip_gradients(net)

            # add noises to parameters（注意是加到参数的，未必匹配）
            if self.args.dp_mechanism != 'no_dp':
                if self.args.dithering == 'noise':
                    self.dithering(net)
                else:
                    self.add_noise(net)

            optimizer.step()
            scheduler.step()

            loss_client = loss.item()
        self.lr = scheduler.get_last_lr()[0]
        return net.state_dict(), loss_client

    def clip_gradients(self, net):
        if self.args.dp_mechanism == 'Laplace':
            # Laplace use 1 norm
            self.per_sample_clip(net, self.args.dp_clip, norm=1)
        elif self.args.dp_mechanism == 'Gaussian' or self.args.dp_mechanism == 'MA':
            # Gaussian use 2 norm
            self.per_sample_clip(net, self.args.dp_clip, norm=2)

    def per_sample_clip(self, net, clipping, norm):
        grad_samples = [x.grad_sample for x in net.parameters()]
        per_param_norms = [
            g.reshape(len(g), -1).norm(norm, dim=-1) for g in grad_samples
        ]
        #print(per_param_norms)
        per_sample_norms = torch.stack(per_param_norms, dim=1).norm(norm, dim=1)
        per_sample_clip_factor = (
            torch.div(clipping, (per_sample_norms + 1e-6))
        ).clamp(max=1.0)
        for grad in grad_samples:
            factor = per_sample_clip_factor.reshape(per_sample_clip_factor.shape + (1,) * (grad.dim() - 1))
            grad.detach().mul_(factor.to(grad.device))
        # average per sample gradient after clipping and set back gradient
        for param in net.parameters():
            param.grad = param.grad_sample.detach().mean(dim=0)


    def add_noise(self, net):
        sensitivity = cal_sensitivity(self.lr, self.args.dp_clip, len(self.idxs_sample))
        noise_scale = self.noise_scale
        sigma = sensitivity * noise_scale
        for param in net.parameters():
            a1 = param.grad
            n = np.random.normal(loc=0, scale=sigma, size=param.grad.shape)
            a3 = a1.cpu() + n
            param.grad = (a3).to(param.grad.dtype).to(param.grad.device)


    def top_k_clip(self, net):
        r = self.args.r_sparse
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

            y = param.grad_sample
            broadcast = torch.mul(param.grad_sample, x6)
            param.grad_sample = broadcast
            #print(param.grad_sample==0)

        clipping = self.args.dp_clip
        norm = 2
        grad_samples = [x.grad_sample for x in net.parameters()]
        per_param_norms = [
            g.reshape(len(g), -1).norm(norm, dim=-1) for g in grad_samples
        ]
        per_sample_norms = torch.stack(per_param_norms, dim=1).norm(norm, dim=1)
        #print(per_sample_norms)
        per_sample_clip_factor = (
            torch.div(clipping, (per_sample_norms + 1e-6))
        ).clamp(max=1.0)
        for grad in grad_samples:
            factor = per_sample_clip_factor.reshape(per_sample_clip_factor.shape + (1,) * (grad.dim() - 1))
            grad.detach().mul_(factor.to(grad.device))
        # average per sample gradient after clipping and set back gradient

        for param in net.parameters():
            param.grad = param.grad_sample.detach().mean(dim=0)



    # 新增dithering(UK)
    def dithering(self, net):
        # 计算必要参数
        sensitivity = cal_sensitivity(self.lr, self.args.dp_clip, len(self.idxs_sample))
        noise_scale = self.noise_scale
        #print(noise_scale)
        sigma = sensitivity * noise_scale
        #print(sigma)

        for param in net.parameters():
            a1 = param.grad
            v = gamma(shape=1.5, scale=0.5, size=param.grad.shape)
            delta = 2 * sigma * np.sqrt(v)
            u = uniform(low=-delta / 2, high=delta / 2, size=param.grad.shape)
            # a1 = param.grad.cpu()
            a2 = torch.round((a1.cpu() + u) / delta - 0.5)
            a3 = a2 * delta + delta/2 - u
            param.grad = (a3).to(param.grad.dtype).to(param.grad.device)


class LocalUpdateDPSerial(LocalUpdateDP):
    def __init__(self, args, dataset=None, idxs=None):
        super().__init__(args, dataset, idxs)

    def train(self, net):
        net.train()
        # train and update
        optimizer = torch.optim.SGD(net.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=self.args.lr_decay)
        losses = 0
        for images, labels in self.ldr_train:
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

                # sparse项是自己添加的
                if self.args.sparse == 'topk':
                    self.top_k_clip(net)

                if self.args.if_clip != 'no':
                    if self.args.sparse != 'topk':
                        self.clip_gradients(net)

                grads = [param.grad.detach().clone() for param in net.parameters()]
                for idx, grad in enumerate(grads):
                    total_grads[idx] += torch.mul(torch.div((end - start), len(images)), grad)
                losses += loss.item() * (end - start)

            for i, param in enumerate(net.parameters()):
                param.grad = total_grads[i]

            # add noises to parameters（注意是加到参数的，未必匹配）
            if self.args.dp_mechanism != 'no_dp':
                if self.args.dithering == 'noise':
                    self.dithering(net)
                else:
                    self.add_noise(net)

            optimizer.step()
            scheduler.step()

            self.lr = scheduler.get_last_lr()[0]
        return net.state_dict(), losses / len(self.idxs_sample)
