import os
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import pandas as pd
from collections import defaultdict

# 配置参数
base_pred_dir = "/root/autodl-tmp/AL_SPI-main/res_0414"  # 实验根目录
exp_versions = ['exp1_training_strategy2', 'exp2_training_strategy2', 'exp3_training_strategy2']  # 三个实验版本
checkpoint_num = 160  # 检查点编号
true_label_path = "/root/autodl-tmp/AL_SPI-main/process/totlabel_test_extend.npy"  # 真实标签路径

# 加载真实标签
y_true = np.load(true_label_path)
if y_true.ndim > 1:
    y_true = np.argmax(y_true, axis=1)

# 初始化数据结构存储结果
method_data = defaultdict(list)

# 遍历每个实验版本
for exp_version in exp_versions:
    # 构建当前实验预测目录
    pred_dir = os.path.join(base_pred_dir, exp_version, str(checkpoint_num))
    if not os.path.exists(pred_dir):
        print(f"Warning: {pred_dir} not exists, skip")
        continue
    
    # 获取所有预测文件
    pred_files = [f for f in os.listdir(pred_dir) if f.endswith("_test.npy")]
    if not pred_files:
        print(f"Warning: No predictions in {pred_dir}, skip")
        continue

    # 处理每个预测文件
    for pred_file in pred_files:
        method_name = pred_file.replace("_test.npy", "")
        file_path = os.path.join(pred_dir, pred_file)
        
        try:
            # 加载并处理预测结果
            y_pred = np.load(file_path)
            if y_pred.ndim > 1:
                y_pred = np.argmax(y_pred, axis=1)
            
            # 验证数据一致性
            print(f"y_pred shape:{y_pred.shape}")
            print(f"y_ture shape:{y_true.shape}")
            assert y_true.shape == y_pred.shape, f"Shape mismatch in {method_name}"
            
            # 计算指标
            metrics = {
                'accuracy': round(accuracy_score(y_true, y_pred) * 100, 2),
                'precision': round(precision_score(y_true, y_pred, average='macro') * 100, 2),
                'recall': round(recall_score(y_true, y_pred, average='macro') * 100, 2),
                'f1': round(f1_score(y_true, y_pred, average='macro') * 100, 2)
            }
            method_data[method_name].append(metrics)
            
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")

# 计算平均指标
results = []
for method, runs in method_data.items():
    # 仅处理完成三次实验的方法
    if len(runs) != 3:
        print(f"Skip {method}: incomplete {len(runs)}/3 runs")
        continue
    
    # 计算平均值
    avg_metrics = {
        'Method': method,
        'Accuracy (%)': round(np.mean([m['accuracy'] for m in runs]), 4),
        'Precision (%)': round(np.mean([m['precision'] for m in runs]), 4),
        'Recall (%)': round(np.mean([m['recall'] for m in runs]), 4),
        'F1 Score (%)': round(np.mean([m['f1'] for m in runs]), 4)
    }
    results.append(avg_metrics)

# 生成并保存结果
if results:
    df = pd.DataFrame(results)
    
    # 添加标准差信息（可选）
    # for metric in ['Accuracy (%)', 'Precision (%)', 'Recall (%)', 'F1 Score (%)']:
    #     df[f'{metric} ±std'] = df.apply(lambda x: 
    #         f"{x[metric]}±{round(np.std([m[metric[:-3]] for m in method_data[x['Method']]), 2)}", 
    #         axis=1
    #     )
    
    # 保存结果到Excel
    output_path = os.path.join(base_pred_dir, f"average_metrics_cp{checkpoint_num}.xlsx")
    df.to_excel(output_path, index=False)
    print(f"Results saved to {output_path}")
    print("\nFinal Results:")
    print(df.to_string(index=False))
else:
    print("No valid results to save!")