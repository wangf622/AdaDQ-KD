import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

def test_img(net_g, datatest, args):
    net_g.eval()
    # testing
    test_loss = 0
    correct = 0
    dataset_size = 0
    data_loader = DataLoader(datatest, batch_size=args.bs)
    l = len(data_loader)
    for idx, (data, target) in enumerate(data_loader):

        if torch.cuda.is_available():  # 如果可以的话存储到gpu
            data = data.cuda()
            target = target.cuda()

        dataset_size += data.size()[0]
        output = net_g(data)  # 训练预测
        test_loss += torch.nn.functional.cross_entropy(output, target)  # 计算损失函数cross_entropy交叉熵误差

        pred = output.data.max(1)[1]  # get the index of the max log-probability
        # 统计预测结果与真实标签的匹配个数
        correct += pred.eq(target.data.view_as(pred)).cpu().sum().item()

    accuracy = 100.0 * (float(correct) / float(dataset_size))
    # 计算总损失值
    test_loss = test_loss / dataset_size

    return accuracy, test_loss