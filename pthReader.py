import torch

# 加载检查点文件，自动转换为字典
checkpoint = torch.load('./checkpoint_350_.pth.tar', map_location=torch.device('cpu'))  # 若在CPU上加载

# 查看字典中的键
print("检查点中的键:", checkpoint.keys())