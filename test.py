# -*- coding: utf-8 -*-
"""
Modified for inference only
"""

import numpy as np
import os
import torch
import random
from dataset_model_origin import FeasDataset, MLP, get_augmentation, get_dataset, get_network
from utils import evaluation  # 只保留评估函数

import argparse

# 简化参数解析器，只保留必要参数
parser = argparse.ArgumentParser(description='Model Testing')
parser.add_argument('--expid', default='1', type=str, help='experiment id')
parser.add_argument('--dataset_name', default='SPD_real', type=str, help='dataset name')
parser.add_argument('--dataset_path', default='/root/autodl-tmp/AL_SPI-main/data/SPD_real/', type=str)
parser.add_argument('--network', default='res18', type=str, help='network architecture')
parser.add_argument('--batchsize_evaluation', default=256, type=int, help='batch size for evaluation')
parser.add_argument('--num_workers', default=0, type=int, help='dataloader workers')
parser.add_argument('--checkpoint_path', required=True, type=str, help='path to trained checkpoint')
parser.add_argument('--classifier_type', default='MLP', type=str, help='Linear or MLP')
parser.add_argument('--classifier_dim', default='512,512,11', type=str, help='classifier dimensions')

args = parser.parse_args()

def setup_seed(seed):
    # 保持确定性设置
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True



# 创建测试数据集
transform_test = get_augmentation(args, train=False)
testset = get_dataset(args, transform_test, index=None, train=False, random_single=2)

# 创建测试数据加载器
test_loader = torch.utils.data.DataLoader(
    testset,
    batch_size=args.batchsize_evaluation,
    num_workers=args.num_workers,
    shuffle=False,
    drop_last=False
)

# 初始化模型结构
indim_classifier, hiddim_classifier, outdim_classifier = args.classifier_dim.split(',')
indim_classifier, hiddim_classifier, outdim_classifier = int(indim_classifier), [int(hiddim_classifier)], int(outdim_classifier)

# 初始化分类器
if args.classifier_type == 'MLP':
    classifier = MLP(indim_classifier, hiddim_classifier, outdim_classifier)
elif args.classifier_type == 'Linear':
    classifier = torch.nn.Linear(indim_classifier, outdim_classifier)
else:
    raise NotImplementedError

# 初始化主干网络
model = get_network(args)
model.fc = torch.nn.Identity()  # 根据原始代码结构调整

# 加载训练好的权重
if torch.cuda.is_available():
    checkpoint = torch.load(args.checkpoint_path)
else:
    checkpoint = torch.load(args.checkpoint_path, map_location=torch.device('cpu'))

# 加载权重
model.load_state_dict(checkpoint['model_state_dict'])
classifier.load_state_dict(checkpoint['classifier_state_dict'])

# 设备设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
classifier = classifier.to(device)

# 设置评估模式
model.eval()
classifier.eval()

# 执行测试
test_acc = evaluation(test_loader, classifier, model=model)

print(f'Final Test Accuracy: {test_acc:.4f}')