# -*- coding: utf-8 -*-
"""
Created on Sun Mar 12 13:38:54 2023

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

# def get_dataset(args, transform, index = None, train=True, random_single = 0):
 
#     if args.dataset_name == 'SPD_real' or args.dataset_name == 'SPD_syn':
#         if train:
#             # dataset = MultiPhotonImageFolder(root = os.path.join(args.dataset_path, 'train'), indices= index, transform = transform, num_photon_images = args.num_generate_photon, random_single = random_single)
#             dataset = MultiPhotonNpzFolder(root = os.path.join(args.dataset_path, 'train'), indices= index, transform = transform, random_single = random_single)
        
#         else:
#             assert index is None, 'wrong test idx setting'
#             test_split = getattr(args, "test_split", "test")
#             dataset = MultiPhotonNpzFolder(
#                 root=os.path.join(args.dataset_path, test_split),
#                 indices=index,
#                 transform=transform,
#                 random_single=random_single
#             )
            
#     else:
#         raise NotImplementedError

#     return dataset

def get_dataset(args, transform, index=None, train=True, random_single=0):
    if args.dataset_name == 'SPD_real' or args.dataset_name == 'SPD_syn':
        num_sim_views = getattr(args, "num_generate_photon", 5)

        if train:
            dataset = MultiPhotonNpzFolder(
                root=os.path.join(args.dataset_path, 'train'),
                indices=index,
                transform=transform,
                random_single=random_single,
                num_sim_views=num_sim_views
            )

        else:
            assert index is None, 'wrong test idx setting'

            test_split = getattr(args, "test_split", "test")
            test_independent = getattr(args, "test_independent", 1)

            if test_independent == 1:
                dataset = SingleNpzFolder(
                    root=os.path.join(args.dataset_path, test_split),
                    transform=transform
                )
            else:
                dataset = MultiPhotonNpzFolder(
                    root=os.path.join(args.dataset_path, test_split),
                    indices=index,
                    transform=transform,
                    random_single=random_single,
                    num_sim_views=num_sim_views
                )

    else:
        raise NotImplementedError

    return dataset

def get_augmentation(args, train):
    
    if train:
        if args.dataset_name == 'SPD_real' or args.dataset_name == 'SPD_syn':

            #mean, std = [], []
            transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.Resize((96,96)),
                transforms.Normalize(0.949754, 2.252917)])

            
            
        else:
            raise NotImplementedError
            
    else:
        if args.dataset_name == 'SPD_real' or args.dataset_name == 'SPD_syn':
  
            transform = transforms.Compose([
                transforms.Resize((96,96)),
                transforms.Normalize(0.949754, 2.252917)

            ])
            
        else:
            raise NotImplementedError
    
    return transform

def get_network(args):
    

    if args.network == 'res18':
        from cifar_resnet_1 import resnet18
        model = resnet18()

    else:
        raise NotImplementedError
    
    return model

class FeasDataset(Dataset):
    def __init__(self, x, y, noise_scale):
        self.x = x
        self.y = y
        self.noise_scale = noise_scale

    def __len__(self):
        return len(self.y) 

    def __getitem__(self, idx):
        if self.noise_scale is None:
            return self.x[idx,:], self.y[idx], idx
        else:
            return np.random.normal(self.x[idx,:], scale = self.noise_scale[self.y[idx],:]), self.y[idx], idx
        

class MLP(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim=[2048], out_dim=2048):
        super().__init__()
        self.layer1 = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden_dim[0]),
            torch.nn.BatchNorm1d(hidden_dim[0]),
            torch.nn.ReLU(inplace=True)
        )
        
        if len(hidden_dim) == 1:
            self.layer2 = torch.nn.Sequential(
                torch.nn.Linear(hidden_dim[0], out_dim)
                # torch.nn.BatchNorm1d(out_dim)
            )
            self.num_layers = 1
        else:
            self.layer2 = torch.nn.Sequential(
                torch.nn.Linear(hidden_dim[0], hidden_dim[1]),
                torch.nn.BatchNorm1d(hidden_dim[1]),
                torch.nn.ReLU(inplace=True)
            )
            self.layer3 = torch.nn.Sequential(
                torch.nn.Linear(hidden_dim[1], out_dim)
                # torch.nn.BatchNorm1d(out_dim)
            )
            self.num_layers = 2
            
        self.emb = None
        
    # def set_layers(self, num_layers):
    #     self.num_layers = num_layers

    def forward(self, x):
        
        x = self.layer1(x)
        if self.num_layers == 1:
            self.emb = x.clone()
            x = self.layer2(x)
        else:
            x = self.layer2(x)
            self.emb = x.clone()
            x = self.layer3(x)
        return x      


class MultiPhotonNpzFolder(Dataset):
    """
    适配这种一组数据结构：

        apple_0.npz        # 真值 / 原始成像
        apple_0_0.npz      # 第 1 个仿真
        apple_0_1.npz      # 第 2 个仿真
        apple_0_2.npz      # 第 3 个仿真
        apple_0_3.npz      # 第 4 个仿真
        apple_0_4.npz      # 第 5 个仿真

    通过 num_sim_views 控制使用几个仿真数据：

        num_sim_views=1 -> 1真值 + 1仿真
        num_sim_views=2 -> 1真值 + 2仿真
        num_sim_views=3 -> 1真值 + 3仿真
        num_sim_views=4 -> 1真值 + 4仿真
        num_sim_views=5 -> 1真值 + 5仿真
    """

    def __init__(self, root, indices=None, transform=None, random_single=0, num_sim_views=5):
        super(MultiPhotonNpzFolder, self).__init__()
        self.root = root
        self.transform = transform
        self.random_single = random_single
        self.num_sim_views = int(num_sim_views)

        if self.num_sim_views < 1 or self.num_sim_views > 5:
            raise ValueError(
                f"num_sim_views should be in [1, 5], but got {self.num_sim_views}"
            )

        # 真值文件：
        # base_name -> truth npz path
        self.truth_map = {}

        # 仿真文件：
        # base_name -> {photon_id: sim npz path}
        self.photon_map = {}

        # base_name -> label
        self.base_to_label = {}

        all_folders = [
            d for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d)) and not d.startswith('.')
        ]

        for folder_name in sorted(all_folders):
            label_dir = os.path.join(root, folder_name)

            try:
                label = int(folder_name)
            except ValueError:
                print(f"Warning: folder '{folder_name}' cannot be converted to int label.")
                continue

            npz_files = sorted(glob.glob(os.path.join(label_dir, "*.npz")))

            for fpath in npz_files:
                fname = os.path.basename(fpath)[:-4]  # remove .npz
                parts = fname.split('_')

                # 仿真文件格式：
                # apple_0_0 -> base_name=apple_0, photon_id=0
                # apple_0_1 -> base_name=apple_0, photon_id=1
                #
                # 真值文件格式：
                # apple_0 -> base_name=apple_0
                if len(parts) >= 3 and parts[-1].isdigit():
                    base_name = "_".join(parts[:-1])
                    photon_id = int(parts[-1])

                    if base_name not in self.photon_map:
                        self.photon_map[base_name] = {}

                    self.photon_map[base_name][photon_id] = fpath
                    self.base_to_label[base_name] = label

                else:
                    base_name = fname
                    self.truth_map[base_name] = fpath
                    self.base_to_label[base_name] = label

        # 只保留“真值存在，并且前 num_sim_views 个仿真都存在”的完整组
        valid_bases = []

        all_base_names = sorted(set(self.truth_map.keys()) | set(self.photon_map.keys()))

        for base_name in all_base_names:
            if base_name not in self.truth_map:
                print(f"Warning: {base_name} missing truth npz, skipped.")
                continue

            if base_name not in self.photon_map:
                print(f"Warning: {base_name} missing simulation npz, skipped.")
                continue

            sim_dict = self.photon_map[base_name]

            complete = True
            for k in range(self.num_sim_views):
                if k not in sim_dict:
                    print(f"Warning: {base_name} missing sim _{k}.npz, skipped.")
                    complete = False
                    break

            if complete:
                valid_bases.append(base_name)

        self.all_bases = valid_bases

        if indices is None:
            self.indices = list(range(len(self.all_bases)))
        else:
            self.indices = indices

        print(
            f"MultiPhotonNpzFolder loaded: root={root}, "
            f"groups={len(self.all_bases)}, "
            f"num_sim_views={self.num_sim_views}, "
            f"total_views_per_group={1 + self.num_sim_views}"
        )

    def __len__(self):
        return len(self.indices)

    def _read_depth_from_npz(self, fpath):
        data = np.load(fpath)

        # 兼容你之前不同版本生成的数据
        if "depth" in data.files:
            depth = data["depth"]
        elif "depth_raw" in data.files:
            depth = data["depth_raw"]
        elif "Z_true" in data.files:
            depth = data["Z_true"]
        else:
            raise KeyError(
                f"{fpath} does not contain depth/depth_raw/Z_true. "
                f"Available keys: {data.files}"
            )

        return depth

    def __getitem__(self, idx):
        base_index = self.indices[idx]
        base_name = self.all_bases[base_index]

        truth_path = self.truth_map[base_name]
        sim_dict = self.photon_map[base_name]
        label = self.base_to_label[base_name]

        # 1. 读取真值
        z_true = self._read_depth_from_npz(truth_path)
        z_true_t = torch.from_numpy(z_true).float().unsqueeze(0)  # [1, H, W]

        # 2. 读取前 num_sim_views 个仿真数据
        depth_list = []

        for photon_id in range(self.num_sim_views):
            sim_path = sim_dict[photon_id]
            depth_ssp = self._read_depth_from_npz(sim_path)
            depth_ssp_t = torch.from_numpy(depth_ssp).float().unsqueeze(0)
            depth_list.append(depth_ssp_t)

        # 3. 最终图像列表：1真值 + K仿真
        images_list = [z_true_t] + depth_list

        if self.random_single == 0:
            # 只返回真值
            chosen_image = images_list[0]
            images_tensor = chosen_image.unsqueeze(0)  # [1, 1, H, W]

            label_tensor = torch.tensor([label], dtype=torch.long)
            sample_idx_tensor = torch.tensor([base_index], dtype=torch.long)

            if self.transform is not None:
                images_tensor = self.transform(images_tensor)

            return images_tensor, label_tensor, sample_idx_tensor

        elif self.random_single == 1:
            # 从 1真值 + K仿真 中随机取 1 张
            chosen_image = random.choice(images_list)
            images_tensor = chosen_image.unsqueeze(0)  # [1, 1, H, W]

            label_tensor = torch.tensor([label], dtype=torch.long)
            sample_idx_tensor = torch.tensor([base_index], dtype=torch.long)

            if self.transform is not None:
                images_tensor = self.transform(images_tensor)

            return images_tensor, label_tensor, sample_idx_tensor

        else:
            # 返回完整一组：1真值 + K仿真
            images_tensor = torch.stack(images_list, dim=0)  # [1+K, 1, H, W]
            n_images = images_tensor.shape[0]

            label_tensor = torch.tensor([label] * n_images, dtype=torch.long)
            sample_idx_tensor = torch.tensor([base_index] * n_images, dtype=torch.long)

            if self.transform is not None:
                images_tensor = self.transform(images_tensor)

            return images_tensor, label_tensor, sample_idx_tensor
        

#新加
class SingleNpzFolder(Dataset):
    """
    Test dataset: treat each .npz file as an independent sample.

    Directory structure:
        root/
          0/
            xxx.npz
            xxx_0.npz
          1/
            yyy.npz
            yyy_0.npz

    Each .npz is returned as one image sample:
        image: [1, H, W]
        label: scalar
        index: scalar
    """

    def __init__(self, root, transform=None):
        super(SingleNpzFolder, self).__init__()
        self.root = root
        self.transform = transform
        self.samples = []

        all_folders = [
            d for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d)) and not d.startswith(".")
        ]

        for folder_name in sorted(all_folders):
            label_dir = os.path.join(root, folder_name)

            try:
                label = int(folder_name)
            except ValueError:
                print(f"Warning: folder '{folder_name}' cannot be converted to int label.")
                continue

            npz_files = sorted(glob.glob(os.path.join(label_dir, "*.npz")))

            for fpath in npz_files:
                self.samples.append((fpath, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fpath, label = self.samples[idx]

        data = np.load(fpath)

        # 兼容不同版本 npz 的键名
        if "depth" in data.files:
            image = data["depth"]
        elif "depth_raw" in data.files:
            image = data["depth_raw"]
        elif "Z_true" in data.files:
            image = data["Z_true"]
        else:
            raise KeyError(
                f"{fpath} does not contain depth/depth_raw/Z_true. "
                f"Available keys: {data.files}"
            )

        image_tensor = torch.from_numpy(image).float().unsqueeze(0)  # [1, H, W]

        if self.transform is not None:
            image_tensor = self.transform(image_tensor)

        label_tensor = torch.tensor(label, dtype=torch.long)
        sample_idx_tensor = torch.tensor(idx, dtype=torch.long)

        return image_tensor, label_tensor, sample_idx_tensor
