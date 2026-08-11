# import torch

# checkpoint_path = "./checkpoint_350_.pth.tar"
# checkpoint = torch.load(checkpoint_path)
# print(checkpoint.keys())

# epoch = checkpoint['epoch']
# print(f"epoch: {epoch}")
# classifier_state_dict = checkpoint['classifier_state_dict']
# # print(f"classifier_state_dict: {classifier_state_dict}")
# # model_state_dict = checkpoint['model_state_dict']
# # print(f"model_state_dict: {model_state_dict}")

# from cifar_resnet_1 import resnet18  # 自定义ResNet18实现
# model = resnet18(classifier_state_dict)

import torch
from cifar_resnet_1 import resnet18

# 加载检查点
checkpoint = torch.load("./checkpoint_350_.pth.tar")

# 创建模型实例（根据实际实现可能需要参数如 num_classes）
model = resnet18(num_classes=10)  # 假设分类数为10

# 加载完整模型参数（推荐）
model.load_state_dict(checkpoint['model_state_dict'])

# 或者仅加载分类器参数（如果结构允许）
# model.classifier.load_state_dict(checkpoint['classifier_state_dict'])