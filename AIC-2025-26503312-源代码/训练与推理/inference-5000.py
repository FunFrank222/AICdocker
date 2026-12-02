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
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    model_name = 'swin_base'
    num_classes = 5000

    def choose_batch_size(dev, model_tag):
        free_mem, total_mem = torch.cuda.mem_get_info(dev)
        free_gb = free_mem / (1024 ** 3)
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

    # 获取模型并加载权重（优先选择最佳检查点）
    import glob
    # 与 train.py 对齐默认检查点根目录
    checkpoint_dir = os.getenv("CHECKPOINT_DIR", "/root/swinbase/checkpoints/good_by45")
    checkpoints = glob.glob(f"{checkpoint_dir}/checkpoint_epoch_*.pth")

    # 架构检查函数（保持原逻辑）
    def is_convnext_state_dict(sd):
        if not isinstance(sd, dict):
            return False
        keys = list(sd.keys())
        hit = any(k.startswith(('stem.', 'stages.')) for k in keys)
        miss = any(k.startswith(('layers.', 'patch_embed.')) for k in keys)
        return hit and not miss

    def is_swin_state_dict(sd):
        if not isinstance(sd, dict):
            return False
        keys = list(sd.keys())
        hit = any(k.startswith(('layers.', 'patch_embed.')) for k in keys)
        miss = any(k.startswith(('stem.', 'stages.')) for k in keys)
        return hit and not miss

    # 新增：优先从 best_ckpts.json 选择“最高的”检查点
    best_ckpt_path = None
    best_ckpt = None
    try:
        best_board_path = os.path.join(checkpoint_dir, 'best_ckpts.json')
        if os.path.isfile(best_board_path):
            with open(best_board_path, 'r') as f:
                board = json.load(f)
            if isinstance(board, list) and len(board) > 0:
                def score_key(item):
                    return (
                        float(item.get('score', float('-inf'))),
                        float(item.get('acc', -1.0)),
                        -float(item.get('loss', float('inf')))
                    )
                top = max(board, key=score_key)
                candidate_path = top.get('path')
                if candidate_path and os.path.isfile(candidate_path):
                    best_ckpt_path = candidate_path
                    try:
                        best_ckpt = torch.load(best_ckpt_path, map_location='cpu')
                    except Exception:
                        best_ckpt = None
    except Exception:
        pass

    # 回退：按架构筛选 + loss/acc 选择
    if best_ckpt_path is None and checkpoints:
        candidates = []
        for ckpt_path in checkpoints:
            try:
                ckpt_cpu = torch.load(ckpt_path, map_location='cpu')
                sd = ckpt_cpu.get('model_state_dict', None)
                ok = True
                if model_name.startswith('convnext'):
                    ok = sd and is_convnext_state_dict(sd)
                elif model_name.startswith('swin'):
                    ok = sd and is_swin_state_dict(sd)
                if ok:
                    loss = ckpt_cpu.get('loss', float('inf'))
                    acc = ckpt_cpu.get('acc', -1.0)
                    candidates.append((ckpt_path, loss, acc, ckpt_cpu))
            except Exception:
                pass
        if candidates:
            candidates.sort(key=lambda x: (x[1], -x[2]))
            best_ckpt_path, _, _, best_ckpt = candidates[0]

    # 若检查点提供 num_classes，则覆盖
    if best_ckpt and 'num_classes' in best_ckpt:
        num_classes = int(best_ckpt['num_classes'])

    # 在调用 predict 前，先创建测试数据加载器（避免 NameError）
    test_dir = '/root/data/webfg5000/test_B/test_B'
    test_loader = get_data_loaders(train_dir=None, test_dir=test_dir, batch_size=batch_size, mode='test')

    # 若找到检查点，则将输出目录重定向到同一子目录
    if best_ckpt_path:
        checkpoint_dir = os.path.dirname(best_ckpt_path)

    model = get_model(num_classes, model_name)
    if best_ckpt_path is not None:
        print(f"选择最佳检查点: {best_ckpt_path}")
        try:
            checkpoint = torch.load(best_ckpt_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        except Exception as e:
            print(f"加载检查点失败: {e}")
    else:
        # 回退到最终权重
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

    # 进行预测
    predictions = predict(model, test_loader, device)

    # 保存预测结果（写入对应子目录，确保隔离）
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 保存JSON格式
    with open(os.path.join(checkpoint_dir, 'predictions.json'), 'w') as f:
        json.dump(predictions, f)
    print(f"预测完成，JSON结果已保存到 {os.path.join(checkpoint_dir, 'predictions.json')}")

if __name__ == "__main__":
    main()