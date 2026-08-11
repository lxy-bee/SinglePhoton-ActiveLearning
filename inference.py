import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from PIL import Image
import argparse
import os

# 修改后的模型定义（与训练时结构一致）
class ResNet18SingleChannel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # 直接使用ResNet18结构（不嵌套在resnet属性中）
        self.model = torchvision.models.resnet18(pretrained=False)
        # 修改输入通道为1
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # 修改输出层
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)

def load_model(model_path, num_classes):
    # 初始化模型
    model = ResNet18SingleChannel(num_classes=num_classes)
    
    # 加载checkpoint
    checkpoint = torch.load(model_path)
    
    # 修复1：从checkpoint中提取模型参数（兼容不同保存格式）
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # 修复2：去除module前缀（如果是分布式训练保存的权重）
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    
    # 加载参数
    model.load_state_dict(new_state_dict, strict=True)
    model.eval()
    return model

def preprocess(npz_dir):
    """从指定目录加载所有npz文件中的depth_ssp"""
    npz_files = [os.path.join(npz_dir, f) for f in os.listdir(npz_dir) if f.endswith('.npz')]
    
    images = []
    for fpath in npz_files:
        data = np.load(fpath)
        depth_ssp = data['depth_ssp']
        images.append(depth_ssp)
    
    transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    processed = []
    for img_array in images:
        img = Image.fromarray((img_array * 255).astype(np.uint8)).convert('L')
        img_t = transform(img).unsqueeze(0)
        processed.append(img_t)
    
    return torch.cat(processed, dim=0)

def predict(npz_dir, model):
    input_batch = preprocess(npz_dir)
    with torch.no_grad():
        outputs = model(input_batch)
    
    probs = torch.softmax(outputs, dim=1)
    avg_probs = probs.mean(dim=0)
    return avg_probs.argmax().item()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz_dir', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--num_classes', type=int, default=11)
    args = parser.parse_args()

    model = load_model(args.model_path, args.num_classes)
    pred_class = predict(args.npz_dir, model)
    print(f'Predicted Class Index: {pred_class}')