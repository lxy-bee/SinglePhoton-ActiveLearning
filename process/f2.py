# -*- coding: utf-8 -*-
"""
Created on Fri Mar 28 12:25:52 2025

@author: wenzt
"""

import matplotlib
import matplotlib.pyplot as plt
font = {'size': 26}
line = ['-','-.','-*','-^','-+','-d','-s','--']*10
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
          '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'] *10

import numpy as np
import os
import torch

from dataset_model_origin import get_augmentation, get_dataset, get_network
from utils import get_output_emb

import argparse

parser = argparse.ArgumentParser(description='')

parser.add_argument('--dataset_name', default='SPD_real', type=str,
                    help='name of dataset [imagenet, feas, cifar10, imagenet100, pets, vic_cape_howe, cifar10LT]')
parser.add_argument('--dataset_path', default='/root/autodl-tmp/AL_SPI-main/data/SPD_real/', type=str,
                    help='for fine-tune and freezing & mlp')
parser.add_argument('--num_generate_photon', default=5, type=int,
                    help='num of generated single-photon images')

parser.add_argument('--network', default='res18', type=str,
                    help='[res18,res50,clip_ViT-B/32,clip_ViT-B/16]')

parser.add_argument('--batchsize_al_forward', default=512*1, type=int,
                    help='path of testset label')
parser.add_argument('--classifier_dim', default='512,512,11', type=str,
                    help='dims of classifier')

parser.add_argument('--training_mode', default=2, type=int,
                    help='0:MLP_proxy(ours), 1:freezing encoder and training classifier, 2:Fine-tuning, 3:LP-FT')
parser.add_argument('--classifier_type', default='Linear', type=str,
                    help='Linear or MLP')

parser.add_argument('--num_workers', default=8, type=int,
                    help='for dataloader')

args = parser.parse_args()


args = parser.parse_args()
# 定义要处理的实验版本和方法
exp_versions = ['exp1_training_strategy2', 'exp2_training_strategy2', 'exp3_training_strategy2']  # 根据实际实验名称修改
methods = ['coreset']#['random', 'badge', 'batch_inconsistency_learnability', 'coreset', 'entropy', 'margin']

# 固定参数
indim_classifier = 512
outdim_classifier = 11
checkpoint_num = 250
path_totlabel = './totlabel_test.npy'
base_output_path = '/root/autodl-tmp/AL_SPI-main/res_0414'  # 基础输出路径

# 遍历所有实验版本和方法
for exp_version in exp_versions:
    print(f"\nProcessing experiment version: {exp_version}")
    
    for method in methods:
        print(f"\nProcessing method: {method}")
        
        # ================= 动态生成路径 =================
        # checkpoint路径
        path_checkpoint = os.path.join(
            '/root/autodl-tmp/AL_SPI-main/res/realworld_batch20/SPD_real',
            f'SPD_real_{method}_{exp_version}',
            f'checkpoint_{checkpoint_num}_.pth.tar'
        )
        
        # 输出目录路径（每个实验版本单独创建目录）
        path_outputfigs = os.path.join(base_output_path, exp_version, str(checkpoint_num))
        os.makedirs(path_outputfigs, exist_ok=True)  # 确保目录存在
        
        # ================= 模型加载 =================
        model = get_network(args)
        model.fc = torch.nn.Identity()
        classifier = torch.nn.Linear(indim_classifier, outdim_classifier)
        
        # 加载checkpoint
        if os.path.exists(path_checkpoint):
            checkpoint = torch.load(path_checkpoint, map_location=torch.device('cpu'))
            model.load_state_dict(checkpoint['model_state_dict'])
            classifier.load_state_dict(checkpoint['classifier_state_dict'])
        else:
            print(f"Checkpoint not found: {path_checkpoint}")
            continue
        
        # 设备转移
        model.cuda()
        classifier.cuda()
        
        # ================= 测试集预测 =================
        transform_test = get_augmentation(args, train=False)
        testset = get_dataset(args, transform_test, index=None, train=False, random_single=2)
        test_loader = torch.utils.data.DataLoader(
            testset,
            batch_size=args.batchsize_al_forward,
            num_workers=args.num_workers,
            shuffle=False,
            drop_last=False
        )
        
        # 获取预测结果
        totpre, _ = get_output_emb(test_loader, classifier, True, args=args, model=model)
        
        # ================= 结果保存 =================
        save_path = os.path.join(path_outputfigs, f'{method}_test.npy')
        np.save(save_path, totpre)
        print(f"Saved test predictions to: {save_path}")

print("\nAll experiments and methods processed!")