import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
from data_loader import get_data_loaders
from model import get_model

def predict(model, test_loader, device):
    """
    使用训练好的模型进行预测
    
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 设备 (CPU/GPU)
    
    Returns:
        predictions: 预测结果字典 {文件名: 预测类别}
    """
    model.to(device)
    model.eval()
    
    predictions = {}
    
    with torch.no_grad():
        for inputs, filenames in test_loader:
            # 改：channels_last + 非阻塞搬运
            inputs = inputs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            # 改进的TTA实现（概率融合）
            logits0 = model(inputs)
            flipped = torch.flip(inputs, dims=[-1])  # 水平翻转张量
            logits1 = model(flipped)
            probs0 = F.softmax(logits0, dim=1)    # 转为概率分布
            probs1 = F.softmax(logits1, dim=1)    # 转为概率分布
            final_probs = 0.5 * probs0 + 0.5 * probs1  # 概率融合

            _, preds = torch.max(final_probs, 1)
            
            for filename, pred in zip(filenames, preds.cpu().numpy()):
                predictions[filename] = int(pred)
    
    return predictions

def main():
    # 设置参数（针对400类数据集）
    num_classes = 400
    model_name = 'swin_base'

    # 设备与 batch_size（GPU 自适应、CPU 固定）
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    def choose_batch_size(dev, model_tag):
        free_mem, total_mem = torch.cuda.mem_get_info(dev)
        free_gb = free_mem / (1024 ** 3)
        # 新增：Swin Base 推理批量（更轻，可更大）
        if model_tag.startswith('swin'):
            if free_gb >= 20: return 64
            elif free_gb >= 16: return 48
            elif free_gb >= 12: return 32
            elif free_gb >= 8: return 24
            elif free_gb >= 6: return 16
            else: return 12
        return 32
    batch_size = choose_batch_size(device, model_name) if device.type == 'cuda' else 32
    print(f"推理 batch_size: {batch_size}")

    # 获取模型并加载权重
    checkpoint_dir = os.getenv("CHECKPOINT_DIR", "/root/swinbase/checkpoints/cluster_keep_best")

    # 使用 best_ckpts.json 中得分最高的模型
    best_ckpt_path = None
    best_ckpt = None
    
    best_ckpts_json = os.path.join(checkpoint_dir, 'best_ckpts.json')
    if os.path.exists(best_ckpts_json):
        try:
            with open(best_ckpts_json, 'r') as f:
                best_ckpts = json.load(f)
            if best_ckpts:
                # 按得分降序排序，选择得分最高的
                best_ckpts.sort(key=lambda x: x.get('score', 0), reverse=True)
                best_entry = best_ckpts[0]
                best_ckpt_path = best_entry['path']
                if os.path.exists(best_ckpt_path):
                    best_ckpt = torch.load(best_ckpt_path, map_location='cpu')
                    print(f"使用 best_ckpts.json 中得分最高的模型: {best_ckpt_path} (score: {best_entry.get('score', 'N/A')})")
                else:
                    print(f"best_ckpts.json 中的最佳模型路径不存在: {best_ckpt_path}")
                    best_ckpt_path = None
        except Exception as e:
            print(f"读取 best_ckpts.json 失败: {e}")
    else:
        print(f"未找到 best_ckpts.json 文件: {best_ckpts_json}")

    # 若检查点包含训练时的 num_classes，则以其为准，避免分类头不匹配
    if best_ckpt and 'num_classes' in best_ckpt:
        num_classes = int(best_ckpt['num_classes'])

    # 根据检查点路径或类别数选择对应测试集（使用本地 400 类测试集）
    test_dir = r'd:\Aic\最终的代码\test_400'
    test_loader = get_data_loaders(train_dir=None, test_dir=test_dir, batch_size=batch_size, mode='test')

    # 若找到检查点，则将输出目录重定向到同一子目录，保持与训练输出隔离
    if best_ckpt_path:
        checkpoint_dir = os.path.dirname(best_ckpt_path)

    model = get_model(num_classes, model_name)
    if best_ckpt_path is not None:
        print(f"选择匹配架构的检查点: {best_ckpt_path}")
        try:
            checkpoint = torch.load(best_ckpt_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        except Exception as e:
            print(f"加载检查点失败: {e}")
    else:
        # 回退到最终权重（与训练脚本同一目录）
        weights_path = os.path.join(checkpoint_dir, "model_weights.pth")
        if os.path.isfile(weights_path):
            print(f"未找到匹配检查点，回退到最终权重 {weights_path}")
            try:
                sd = torch.load(weights_path, map_location=device)
                model.load_state_dict(sd, strict=False)
            except Exception as e:
                print(f"加载最终权重失败: {e}")
        else:
            print(f"未找到匹配检查点和最终权重，使用预训练权重推理（{model_name} 已自动回退）")
    
    # 进行预测（使用改进的概率融合TTA）
    predictions = predict(model, test_loader, device)

    # 保存预测结果（写入对应子目录，确保隔离）
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 保存JSON格式
    with open(os.path.join(checkpoint_dir, 'predictions.json'), 'w') as f:
        json.dump(predictions, f)
    print(f"预测完成，JSON结果已保存到 {os.path.join(checkpoint_dir, 'predictions.json')}")
    
    # 保存CSV格式
    import pandas as pd
    
    # 将预测结果转换为DataFrame
    results_list = []
    for filename, pred_class in predictions.items():
        results_list.append({'filename': filename, 'predicted_class': pred_class})
    
    df = pd.DataFrame(results_list)
    df = df.sort_values('filename')  # 按文件名排序
    
    csv_path = os.path.join(checkpoint_dir, 'predictions.csv')
    df.to_csv(csv_path, index=False)
    print(f"CSV结果已保存到 {csv_path}")
    print(f"共预测了 {len(predictions)} 个样本")

if __name__ == "__main__":
    main()