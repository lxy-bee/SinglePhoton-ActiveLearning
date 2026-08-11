import argparse
import numpy as np
import torch  # 添加 PyTorch 导入
from torch.utils.data import DataLoader
from dataset_model_origin import get_augmentation, get_dataset

def generate_totlabel(args):
    """生成所有样本的真实标签并保存为 .npy 文件"""
    
    # 1. 加载完整数据集
    transform_test = get_augmentation(args, train=False)
    full_dataset = get_dataset(
        args,
        transform=transform_test,
        index=None,
        train=True,
        random_single=0
    )

    # 2. 提取所有样本的真实标签
    print(f"正在提取数据集 {args.dataset_name} 的标签...")
    totlabel = []
    
    for idx in range(len(full_dataset)):
        data = full_dataset[idx]
        label = data[1]  # 假设标签是返回值的第二个元素
        
        # 显式转换为标量
        if isinstance(label, torch.Tensor):  # 现在可以正确识别 torch 类型
            label = label.item()
        elif isinstance(label, np.ndarray):
            label = label.item()
        
        totlabel.append(label)

    # 3. 保存为 NumPy 数组
    totlabel = np.array(totlabel, dtype=np.int32)
    save_path = "/root/autodl-tmp/AL_SPI-main/check/totlabel.npy"
    np.save(save_path, totlabel)
    print(f"标签已保存至 {save_path}，共 {len(totlabel)} 个样本")


if __name__ == "__main__":
    # 初始化参数（也可通过命令行传入）
    args = argparse.Namespace(
        dataset_name="SPD_real",
        dataset_path="/root/autodl-tmp/AL_SPI-main/data/SPD_real",
        num_generate_photon=5,
        num_workers=8
    )
    
    # 生成 totlabel
    generate_totlabel(args)