import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# 1. 数据加载
data = np.load('./predictions_batch.npz')
indices = data['indices']
predictions = data['predictions']
probabilities = data['probabilities']
labels = data['labels']

# 2. 基础指标计算
unique_labels = np.unique(labels)
accuracy = accuracy_score(labels, predictions)
conf_matrix = confusion_matrix(labels, predictions)

# 3. 改进的分类报告（解决警告问题）
class_report = classification_report(
    labels, 
    predictions, 
    labels=unique_labels,
    zero_division=0  # 处理未预测类别的指标
)

# 4. 概率分析
max_probs = np.max(probabilities, axis=1)
correct_mask = (predictions == labels)
error_mask = ~correct_mask

# 5. 诊断信息
print("="*60)
print(f"模型评估报告（样本总数：{len(labels)}）")
print("="*60)
print(f"整体准确率: {accuracy:.4f}\n")

print("混淆矩阵（行：真实类别，列：预测类别）:")
print(conf_matrix)

print("\n分类性能报告:")
print(class_report)

# 6. 类别分布诊断
print("\n类别分布分析:")
print(f"真实类别分布: {dict(zip(np.unique(labels), np.bincount(labels)))}")
print(f"预测类别分布: {dict(zip(np.unique(predictions), np.bincount(predictions)))}")

missing_classes = set(unique_labels) - set(np.unique(predictions))
if missing_classes:
    print(f"\n警告：以下类别未被预测到: {missing_classes}")

# 7. 混淆矩阵可视化
plt.figure(figsize=(10, 8))
sns.heatmap(conf_matrix, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=unique_labels,
            yticklabels=unique_labels)
plt.title('Confusion Matrix Heatmap')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# 8. 概率分布分析
print("\n概率分布分析:")
print(f"正确预测的平均置信度: {np.mean(max_probs[correct_mask]):.4f}")
print(f"错误预测的平均置信度: {np.mean(max_probs[error_mask]):.4f}")

# 9. 高置信度错误分析
high_conf_threshold = 0.8
high_conf_errors = indices[error_mask & (max_probs > high_conf_threshold)]

if len(high_conf_errors) > 0:
    print(f"\n高置信度错误样本（置信度 > {high_conf_threshold}）:")
    print("样本索引:", high_conf_errors)
else:
    print("\n未发现高置信度错误样本")