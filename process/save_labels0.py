# -*- coding: utf-8 -*-
"""
Created on Fri Mar 21 12:01:35 2025

@author: wenzt
"""

import numpy as np
import os
import torch
from torch.utils.data import Dataset
from torchvision import datasets
from PIL import Image
from torchvision.datasets.folder import ImageFolder, default_loader
import torch.nn.functional as F 
import torchvision
import torchvision.transforms as transforms

import glob
import random

# class MultiPhotonNpzFolder(Dataset):
#     """
#     针对 .npz 格式文件的多光子图数据集，支持根据文件夹名识别类别标签。
    
#     假设目录结构为:
#         root/
#           0/
#             baseA_0.2_3.npz
#             baseA_0.2_5.npz
#             ...
#           1/
#             baseB_0.2_3.npz
#             baseB_0.2_5.npz
#             ...
#           2/
#             ...
#     其中文件夹 "0", "1", "2" 等用来区分不同类别。

#     每个 .npz 文件中假设包含:
#       - 'Z_true': 原始深度图 (shape: [H, W])
#       - 'depth_ssp': 该仿真参数下生成的单光子深度图 (shape: [H, W])

#     在非随机模式下 (random_single=False):
#       - 只取该 base_name 下第一个 .npz 文件里的 Z_true (真值深度图),
#       - 再把所有 .npz 文件中的 depth_ssp 加进来 => 共 1+M 张图 (M=该 base 的 npz 数量).

#     在随机模式下 (random_single=True):
#       - 先同样收集“(第一个文件的Z_true + 所有文件的depth_ssp)”，得到 1+M 张图，
#       - 然后从这 1+M 张图中随机取 1 张返回。

#     返回的数据格式:
#       images_tensor: [N, 1, H, W] (N=1+M 或随机取1张 => N=1)
#       labels_tensor: [N] (全为同一个 label)
#       indices_tensor: [N] (对应 base 索引)

#     Args:
#         root (str): 数据集根目录
#         indices (list, optional): 指定只使用哪些 base_name(按内部排序的索引)。若为 None，使用所有。
#         transform (callable, optional): 对 [H, W] 或 [C, H, W] 格式的图像进行处理/变换的函数。
#         random_single (int): 返回真值0， 随机只返回 1 张图 (1), 还是返回全部 (2)。
#     """
#     def __init__(self, root, indices=None, transform=None, random_single=0):
#         super(MultiPhotonNpzFolder, self).__init__()
#         self.root = root
#         self.transform = transform
#         self.random_single = random_single

#         # photon_map:  dict[ base_name -> list_of_npz_paths ]
#         self.photon_map = {}
#         # base_to_label: dict[ base_name -> label ]
#         self.base_to_label = {}

#         # 1) 获取所有子文件夹(这些文件夹名即为标签)
#         all_folders = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
#         # e.g. ["0", "1", "2", ...]

#         for folder_name in sorted(all_folders):
#             label_dir = os.path.join(root, folder_name)
#             if not os.path.isdir(label_dir):
#                 continue
#             # 尝试将文件夹名转成 int 作为 label
#             try:
#                 label = int(folder_name)
#             except ValueError:
#                 # 如果文件夹名不是纯数字，视需求决定如何处理
#                 # 这里示例直接跳过或抛异常
#                 print(f"Warning: folder '{folder_name}' cannot be converted to int label.")
#                 continue

#             # 2) 在该文件夹内找所有 .npz 文件
#             npz_files = glob.glob(os.path.join(label_dir, "*.npz"))
            
#             assert len(npz_files) % 4 == 0,  'Warning: missing generated data'
            
#             for fpath in npz_files:
#                 fname = os.path.basename(fpath)
#                 fname_no_ext = fname[:-4]  # 去掉 .npz
#                 parts = fname_no_ext.split('_')
#                 if len(parts) < 2:
#                     base_name = fname_no_ext
#                 else:
#                     base_name = "_".join(parts[:-1])

#                 # 将这个 npz 加入 photon_map
#                 if base_name not in self.photon_map:
#                     self.photon_map[base_name] = []
#                 self.photon_map[base_name].append(fpath)
#                 # if not (parts[-1] == '3' and (parts[-2] == '1.0' or parts[-2] == '0.04' or parts[-2] == '0.1') ): #     self.photon_map[base_name].append(fpath)

#                 # 为该 base_name 记录它所在文件夹的 label
#                 self.base_to_label[base_name] = label

#         # 收集所有 base_name，排序后根据 indices 进行筛选
#         self.all_bases = sorted(self.photon_map.keys())
#         if indices is None:
#             self.indices = list(range(len(self.all_bases)))
#         else:
#             self.indices = indices

#     def __len__(self):
#         return len(self.indices)

#     def __getitem__(self, idx):
#         # 找到对应的 base_name
#         base_index = self.indices[idx]
#         base_name = self.all_bases[base_index]
#         file_list = self.photon_map[base_name]  # 该 base 下所有 .npz
#         label = self.base_to_label[base_name]

#         # 如果 base 下没有任何文件(极端情况)
#         if len(file_list) == 0:
#             raise ValueError(f"No .npz files found for base_name={base_name}.")

#         # --- 第一个 npz 文件中的 Z_true ---
#         data_first = np.load(file_list[0])
#         z_true = data_first["Z_true"]  # shape: [H, W]

#         # 转成 [1, H, W]
#         z_true_t = torch.from_numpy(z_true).float().unsqueeze(0)

#         # --- 所有 .npz 文件的 depth_ssp ---
#         depth_list = []
#         for fpath in file_list:
#             data_cur = np.load(fpath)
#             depth_ssp = data_cur["depth_ssp"]
#             depth_ssp_t = torch.from_numpy(depth_ssp).float().unsqueeze(0)
#             depth_list.append(depth_ssp_t)

#         # 整合 => “1 + M” 张图
#         # (1) 第一个 .npz 的 Z_true
#         # (2) 所有 npz 的 depth_ssp
#         images_list = [z_true_t] + depth_list

#         if self.random_single == 0:
#             chosen_image = images_list[0]  # shape: [1, H, W]
#             # 拼装成 [N, C, H, W] => 此处 N=1, C=1
#             images_tensor = chosen_image.unsqueeze(0)  # => [1, 1, H, W]

#             label_tensor = torch.tensor([label], dtype=torch.long)
#             sample_idx_tensor = torch.tensor([base_index], dtype=torch.long)
            
#             if self.transform is not None:
#                 images_tensor = self.transform(images_tensor)
            
#             return images_tensor, label_tensor, sample_idx_tensor
            
#         elif self.random_single == 1:
#             # 随机模式：从 1+M 张图像里随机取 1 张
#             chosen_image = random.choice(images_list)  # shape: [1, H, W]
#             # 拼装成 [N, C, H, W] => 此处 N=1, C=1
#             images_tensor = chosen_image.unsqueeze(0)  # => [1, 1, H, W]

#             label_tensor = torch.tensor([label], dtype=torch.long)
#             sample_idx_tensor = torch.tensor([base_index], dtype=torch.long)
            
#             if self.transform is not None:
#                 images_tensor = self.transform(images_tensor)
            
#             return images_tensor, label_tensor, sample_idx_tensor

#         else:

#             images_tensor = torch.stack(images_list, dim=0)  # => [1+M, 1, H, W]
#             n_images = images_tensor.shape[0]

#             label_tensor = torch.tensor([label]*n_images, dtype=torch.long)
#             sample_idx_tensor = torch.tensor([base_index]*n_images, dtype=torch.long)
            
#             if self.transform is not None:
#                 images_tensor = self.transform(images_tensor)
            
#             return images_tensor, label_tensor, sample_idx_tensor

class MultiPhotonNpzFolder(Dataset):
    def __init__(self, root, indices=None, transform=None, random_single=2):
        super(MultiPhotonNpzFolder, self).__init__()
        self.root = root
        self.transform = transform
        self.random_single = random_single

        self.photon_map = {}
        self.base_to_label = {}

        # 获取所有子文件夹（类别标签）
        all_folders = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
        
        for folder_name in all_folders:
            label_dir = os.path.join(root, folder_name)
            try:
                label = int(folder_name)
            except ValueError:
                print(f"跳过无效的类别文件夹: {folder_name}")
                continue

            # 收集该类别下的所有.npz文件
            npz_files = glob.glob(os.path.join(label_dir, "*.npz"))
            
            # 修改点1: 移除文件数量检查
            # assert len(npz_files) % 4 == 0, 'Warning: missing generated data'
            
            for fpath in npz_files:
                # 修改点2: 直接使用完整文件名作为base_name
                fname = os.path.basename(fpath)
                base_name = os.path.splitext(fname)[0]  # 移除扩展名
                
                if base_name not in self.photon_map:
                    self.photon_map[base_name] = []
                self.photon_map[base_name].append(fpath)
                self.base_to_label[base_name] = label

        # 排序并筛选base列表
        self.all_bases = sorted(self.photon_map.keys())
        self.indices = indices if indices is not None else list(range(len(self.all_bases)))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        base_index = self.indices[idx]
        base_name = self.all_bases[base_index]
        file_list = self.photon_map[base_name]
        label = self.base_to_label[base_name]

        # 加载数据
        data = np.load(file_list[0])
        z_true = torch.from_numpy(data["Z_true"]).float().unsqueeze(0)
        depth_ssp = torch.from_numpy(data["depth_ssp"]).float().unsqueeze(0)

        # 构建图像列表（Z_true + depth_ssp）
        images_list = [z_true, depth_ssp]

        # 根据模式选择输出
        if self.random_single == 0:   # 只返回真值
            images_tensor = z_true.unsqueeze(0)
        elif self.random_single == 1:  # 随机返回一张
            images_tensor = random.choice(images_list).unsqueeze(0)
        else:                          # 返回全部
            images_tensor = torch.stack(images_list, dim=0)

        # 标签和索引处理
        n_images = images_tensor.shape[0]
        label_tensor = torch.tensor([label] * n_images, dtype=torch.long)
        index_tensor = torch.tensor([base_index] * n_images, dtype=torch.long)

        # 数据增强
        if self.transform:
            images_tensor = self.transform(images_tensor)

        return images_tensor, label_tensor, index_tensor
        
dataset = MultiPhotonNpzFolder(root = '../data/SPD_real/train', random_single = False)
totlabel = dataset.base_to_label
print(len(dataset))

import pickle
with open('totlabel_remove.pkl', 'wb') as f:
    pickle.dump(totlabel, f)
    print("1")
    
with open('totlabel_remove_allbase.pkl', 'wb') as f:
    pickle.dump(dataset.all_bases, f)

with open('totlabel_remove_map.pkl', 'wb') as f:
    pickle.dump(dataset.photon_map, f)


dataset = MultiPhotonNpzFolder(root = '../data/SPD_real/train', random_single = False)
aa = dataset.base_to_label

testbase = dataset.all_bases
totlabel = []
for i in range(len(testbase)):
    totlabel += [ aa[testbase[i]] ]
totlabel = np.array(totlabel)
np.save('totlabel_train.npy', totlabel)

# with open('totlabel_remove_test.pkl', 'wb') as f:
#     pickle.dump(totlabel_test, f)
#     print("2")
