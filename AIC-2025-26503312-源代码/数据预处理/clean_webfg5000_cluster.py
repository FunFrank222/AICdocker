#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WebFG-400 聚类清洗脚本（按类别特征聚类分离噪声）
- 思路：提取每个类别下图片的深度特征（ResNet50 GAP特征，2048维），
        使用 DBSCAN（cosine 距离）聚类，聚类标签为 -1 的点视为噪声；
        其余样本视为正常（可选：删除过小簇）。
- 输出：
  * 保留数据复制到 --output-keep-dir 下的同名类别目录
  * 删除数据复制到 --output-removed-dir 下的同名类别目录
  * 生成 cluster_report.csv（每张图片的聚类信息）与 cluster_summary.txt（每类汇总）

用法示例：
  python scripts/clean_webfg400_cluster.py \
    --input-dir d:/全球校园人工智能算法大赛/webfg400_train_clean/train \
    --output-keep-dir d:/全球校园人工智能算法大赛/webfg400_train_clean/cluster_keep \
    --output-removed-dir d:/全球校园人工智能算法大赛/webfg400_train_clean/cluster_removed \
    --eps 0.30 --min-samples 5 --min-cluster-size 3 --batch-size 64 --device cuda
"""

import os
import argparse
import csv
from typing import List, Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import resnet50
try:
    # Prefer explicit weights if available (avoids deprecated pretrained=True)
    from torchvision.models import ResNet50_Weights
    _HAS_TV_WEIGHTS = True
except Exception:
    _HAS_TV_WEIGHTS = False
from PIL import Image
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_distances
from tqdm import tqdm
import shutil
from concurrent.futures import ThreadPoolExecutor


VALID_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp')


class ImageListDataset(Dataset):
    def __init__(self, img_paths: List[str], transform):
        self.img_paths = img_paths
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        path = self.img_paths[idx]
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img, path


def collect_by_class(input_dir: str) -> Dict[str, List[str]]:
    # 支持 input_dir 下存在 train 的布局
    by_class: Dict[str, List[str]] = {}
    level1 = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]
    if 'train' in [d.lower() for d in level1]:
        base_dir = os.path.join(input_dir, 'train')
        class_dirs = [os.path.join(base_dir, d) for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    else:
        class_dirs = [os.path.join(input_dir, d) for d in level1 if os.path.isdir(os.path.join(input_dir, d))]
    for cls_dir in sorted(class_dirs):
        imgs: List[str] = []
        for root_dir, _, files in os.walk(cls_dir):
            for name in files:
                if name.lower().endswith(VALID_EXTS):
                    imgs.append(os.path.join(root_dir, name))
        if imgs:
            by_class[os.path.basename(cls_dir)] = sorted(imgs)
    return by_class


def build_feature_extractor(device: torch.device, use_compile: bool = False) -> nn.Module:
    #if _HAS_TV_WEIGHTS:
        #backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    #else:
        #backbone = resnet50(pretrained=True)
    # === 添加以下代码 ===
    backbone = resnet50(weights=None)  # 创建一个没有预训练权重的模型
    weights_path = '/project/pretrained_models/resnet50-0676ba61.pth'
    if os.path.exists(weights_path):
        print(f"Loading local pretrained weights for resnet50 from {weights_path}")
        backbone.load_state_dict(torch.load(weights_path, map_location='cpu'))
    else:
        print(f"Warning: Local resnet50 weights not found at {weights_path}. Using random init.")
    # === 添加结束 ===
    modules = list(backbone.children())[:-1]  # 去掉fc，保留到avgpool
    feat = nn.Sequential(*modules)
    feat.eval()
    feat.to(device)
    # 可选：在 PyTorch 2 上对推理模型进行编译以获得速度提升
    if use_compile and hasattr(torch, 'compile'):
        try:
            feat = torch.compile(feat, mode='reduce-overhead')
        except Exception:
            pass
    return feat


def extract_features(model: nn.Module, dataset: Dataset, batch_size: int, device: torch.device, num_workers: int, amp_dtype: torch.dtype | None) -> Tuple[np.ndarray, List[str]]:
    pin_memory = (device.type == 'cuda')
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    feats = []
    paths = []
    with torch.no_grad():
        for imgs, batch_paths in loader:
            imgs = imgs.to(device, non_blocking=True)
            if amp_dtype is not None:
                with torch.cuda.amp.autocast(dtype=amp_dtype):
                    f = model(imgs)
            else:
                f = model(imgs)
            f = torch.flatten(f, 1)
            f = nn.functional.normalize(f, p=2, dim=1)
            f = f.float()  # 强制转换为 float32，提升 scikit-learn 兼容性与稳定性
            feats.append(f.cpu().numpy())
            paths.extend(batch_paths)
    feats = np.concatenate(feats, axis=0) if feats else np.empty((0, 2048), dtype=np.float32)
    return feats, paths


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def copy_files(paths: List[str], base_in: str, base_out: str, workers: int = 1):
    from concurrent.futures import ThreadPoolExecutor
    def do_copy(src: str):
        # 去掉 train 前缀，确保输出为 keep_5000/0000.. 与 removed_5000/0000..
        base_train = os.path.join(base_in, 'train')
        base_start = base_train if os.path.isdir(base_train) else base_in
        rel = os.path.relpath(src, start=base_start)
        dst = os.path.join(base_out, rel)
        ensure_dir(os.path.dirname(dst))
        try:
            shutil.copy2(src, dst)
            return True
        except Exception as e:
            print(f'[WARN] copy failed: {src} -> {dst}: {e}')
            return False
    if workers and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(do_copy, paths))
    else:
        for src in paths:
            do_copy(src)


def choose_batch_size(model: nn.Module, device: torch.device, amp_dtype: torch.dtype | None, candidates=None) -> int:
    import torch
    if candidates is None:
        candidates = [1024, 512, 256, 128, 64, 32]
    chosen = 32
    with torch.no_grad():
        for bs in candidates:
            try:
                x = torch.randn(bs, 3, 224, 224, device=device)
                if amp_dtype is not None and device.type == 'cuda':
                    with torch.cuda.amp.autocast(dtype=amp_dtype):
                        y = model(x)
                else:
                    y = model(x)
                del x, y
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                chosen = bs
                break
            except RuntimeError as e:
                if 'CUDA out of memory' in str(e):
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                    continue
                else:
                    raise
    return chosen


def main():
    # 参数解析区（argparse）
    parser = argparse.ArgumentParser()
    # 关键：统一默认路径，避免与管道输出不一致
    parser.add_argument('--input-dir', type=str, default='/root/data/webfg5000/webinat5000_train')
    parser.add_argument('--output-keep-dir', type=str, default='/root/data/webfg5000/keep_5000')
    parser.add_argument('--output-removed-dir', type=str, default='/root/data/webfg5000/removed_5000')
    parser.add_argument('--eps', type=float, default=0.22, help='DBSCAN 半径（cosine 距离）')
    parser.add_argument('--min-samples', type=int, default=8, help='DBSCAN 最小核心样本数')
    parser.add_argument('--min-cluster-size', type=int, default=8, help='可选：过小簇视为噪声的最小大小')
    parser.add_argument('--batch-size', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--num-workers', type=int, default=16)
    parser.add_argument('--precision', type=str, default='fp16')  # 可改为 'bf16' 如需
    parser.add_argument('--use-compile', action='store_true', default=True)
    parser.add_argument('--exclude-list', type=str, default='', help='排除坏图的路径列表文件，每行一个绝对路径')
    parser.add_argument('--auto-batch', action='store_true', default=False, help='根据GPU显存自适应选择batch_size')
    parser.add_argument('--cpu-workers', type=int, default=os.cpu_count())
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f'Using device: {device}')

    # CUDA 性能选项
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision('medium')
        except Exception:
            pass
    else:
        try:
            torch.set_num_threads(max(1, args.cpu_workers))
            torch.set_num_interop_threads(max(1, args.cpu_workers // 2))
        except Exception:
            pass

    # AMP 数据类型选择
    amp_dtype = None
    if device.type == 'cuda':
        if args.precision == 'fp16':
            amp_dtype = torch.float16
        elif args.precision == 'bf16':
            amp_dtype = torch.bfloat16

    # 定义图像预处理（与 ResNet50 预训练权重一致）
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # 构建特征提取器（去掉 fc，仅保留到 avgpool）
    feat_extractor = build_feature_extractor(device, use_compile=args.use_compile)

    # 确定 batch_size（支持自适应显存）
    if args.batch_size > 0:
        batch_size = args.batch_size
    else:
        if args.auto_batch and device.type == 'cuda':
            batch_size = choose_batch_size(feat_extractor, device, amp_dtype, candidates=[1024, 512, 256, 128, 64, 32])
        else:
            batch_size = 32
    print(f'Final batch_size: {batch_size}')

    ensure_dir(args.output_keep_dir)
    ensure_dir(args.output_removed_dir)

    # 载入排除列表
    exclude_set = set()
    if args.exclude_list and os.path.exists(args.exclude_list):
        with open(args.exclude_list, 'r', encoding='utf-8') as f:
            for line in f:
                p = line.strip()
                if p:
                    exclude_set.add(os.path.normpath(p))

    # 收集并过滤坏图
    by_class = collect_by_class(args.input_dir)
    if exclude_set:
        excluded_count = 0
        for cls in list(by_class.keys()):
            filtered = [p for p in by_class[cls] if os.path.normpath(p) not in exclude_set]
            excluded_count += (len(by_class[cls]) - len(filtered))
            by_class[cls] = filtered
        by_class = {cls: paths for cls, paths in by_class.items() if paths}
        print(f'Excluded {excluded_count} bad images from clustering')

    print(f'Found {len(by_class)} classes in {args.input_dir}')

    report_rows = []
    summary_lines = []
    total_images = 0
    total_removed = 0
    total_kept = 0

    for cls, img_paths in tqdm(by_class.items(), desc='Clustering by class'):
        dataset = ImageListDataset(img_paths, transform)
        feats, paths = extract_features(feat_extractor, dataset, batch_size, device, args.num_workers, amp_dtype)
        n = len(paths)
        total_images += n
        if n == 0:
            continue

        try:
            if device.type == 'cuda' and n <= 5000:
                t = torch.from_numpy(feats).to(device, non_blocking=True)
                sim = (t @ t.T)
                dist = 1.0 - sim
                dist_mx = dist.float().cpu().numpy()
                try:
                    db = DBSCAN(eps=args.eps, min_samples=args.min_samples, metric='precomputed', n_jobs=args.cpu_workers)
                except TypeError:
                    db = DBSCAN(eps=args.eps, min_samples=args.min_samples, metric='precomputed')
                labels = db.fit_predict(dist_mx)
            else:
                try:
                    db = DBSCAN(eps=args.eps, min_samples=args.min_samples, metric='cosine', n_jobs=args.cpu_workers)
                except TypeError:
                    db = DBSCAN(eps=args.eps, min_samples=args.min_samples, metric='cosine')
                labels = db.fit_predict(feats)
        except Exception:
            try:
                db = DBSCAN(eps=args.eps, min_samples=args.min_samples, metric='cosine', n_jobs=args.cpu_workers)
            except TypeError:
                db = DBSCAN(eps=args.eps, min_samples=args.min_samples, metric='cosine')
            labels = db.fit_predict(feats)

        # 统计簇大小
        unique, counts = np.unique(labels, return_counts=True)
        cluster_sizes = {int(l): int(c) for l, c in zip(unique.tolist(), counts.tolist())}

        # 可选：过小簇视为噪声（除 -1 外）
        small_clusters = set()
        for l, c in cluster_sizes.items():
            if l == -1:
                continue
            if c < args.min_cluster_size:
                small_clusters.add(l)

        kept_paths = []
        removed_paths = []
        for p, lab in zip(paths, labels.tolist()):
            is_noise = (lab == -1) or (lab in small_clusters)
            if is_noise:
                removed_paths.append(p)
            else:
                kept_paths.append(p)
            report_rows.append({
                'class': cls,
                'path': p,
                'cluster_id': lab,
                'cluster_size': cluster_sizes.get(lab, 0),
                'is_noise': int(is_noise)
            })

        # 复制文件
        copy_files(kept_paths, args.input_dir, args.output_keep_dir, workers=args.cpu_workers)
        copy_files(removed_paths, args.input_dir, args.output_removed_dir, workers=args.cpu_workers)

        total_kept += len(kept_paths)
        total_removed += len(removed_paths)
        summary_lines.append(
            f'class {cls}: images={n}, clusters={len([c for c in cluster_sizes.keys() if c!=-1])}, '
            f'noise={cluster_sizes.get(-1, 0)}, small_clusters={len(small_clusters)}, kept={len(kept_paths)}, removed={len(removed_paths)}'
        )

    # 写报告
    report_csv = os.path.join(os.path.dirname(args.input_dir), 'cluster_report.csv')
    with open(report_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['class', 'path', 'cluster_id', 'cluster_size', 'is_noise'])
        writer.writeheader()
        writer.writerows(report_rows)

    summary_txt = os.path.join(os.path.dirname(args.input_dir), 'cluster_summary.txt')
    with open(summary_txt, 'w', encoding='utf-8') as f:
        f.write(f'Input: {args.input_dir}\n')
        f.write(f'Keep output: {args.output_keep_dir}\n')
        f.write(f'Removed output: {args.output_removed_dir}\n')
        f.write(f'DBSCAN eps={args.eps}, min_samples={args.min_samples}, min_cluster_size={args.min_cluster_size}\n')
        f.write(f'Total images: {total_images}, kept: {total_kept}, removed: {total_removed}\n\n')
        for line in summary_lines:
            f.write(line + '\n')

    print('Done.')


if __name__ == '__main__':
    main()