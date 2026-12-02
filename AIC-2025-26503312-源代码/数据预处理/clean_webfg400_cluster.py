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
from PIL import Image
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_distances
from tqdm import tqdm
import shutil


VALID_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')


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
    by_class: Dict[str, List[str]] = {}
    for cls in sorted(os.listdir(input_dir)):
        cls_dir = os.path.join(input_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        imgs: List[str] = []
        for name in os.listdir(cls_dir):
            if name.lower().endswith(VALID_EXTS):
                imgs.append(os.path.join(cls_dir, name))
        if imgs:
            by_class[cls] = sorted(imgs)
    return by_class


def build_feature_extractor(device: torch.device) -> nn.Module:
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
    return feat


def extract_features(model: nn.Module, dataset: Dataset, batch_size: int, device: torch.device) -> Tuple[np.ndarray, List[str]]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    feats = []
    paths = []
    with torch.no_grad():
        for imgs, batch_paths in loader:
            imgs = imgs.to(device)
            f = model(imgs)  # (N, 2048, 1, 1)
            f = torch.flatten(f, 1)  # (N, 2048)
            f = nn.functional.normalize(f, p=2, dim=1)
            feats.append(f.cpu().numpy())
            paths.extend(batch_paths)
    feats = np.concatenate(feats, axis=0) if feats else np.empty((0, 2048), dtype=np.float32)
    return feats, paths


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def copy_files(paths: List[str], base_in: str, base_out: str):
    for src in paths:
        # 维持类别子目录结构
        rel = os.path.relpath(src, start=base_in)
        dst = os.path.join(base_out, rel)
        ensure_dir(os.path.dirname(dst))
        try:
            shutil.copy2(src, dst)
        except Exception:
            # 避免单个失败中断整体
            pass


def main():
    parser = argparse.ArgumentParser(description='WebFG-400 聚类清洗（ResNet50特征 + DBSCAN）')
    parser.add_argument('--input-dir', type=str, default=os.path.join(os.getcwd(), 'webfg400_train_clean', 'train'))
    parser.add_argument('--output-keep-dir', type=str, default=os.path.join(os.getcwd(), 'webfg400_train_clean', 'cluster_keep'))
    parser.add_argument('--output-removed-dir', type=str, default=os.path.join(os.getcwd(), 'webfg400_train_clean', 'cluster_removed'))
    parser.add_argument('--eps', type=float, default=0.30, help='DBSCAN 半径（cosine 距离）')
    parser.add_argument('--min-samples', type=int, default=5, help='DBSCAN 最小核心样本数')
    parser.add_argument('--min-cluster-size', type=int, default=3, help='可选：过小簇视为噪声的最小大小')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f'Using device: {device}')

    ensure_dir(args.output_keep_dir)
    ensure_dir(args.output_removed_dir)

    # 预处理
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

    # 特征提取器
    feat_extractor = build_feature_extractor(device)

    by_class = collect_by_class(args.input_dir)
    print(f'Found {len(by_class)} classes in {args.input_dir}')

    report_rows = []
    summary_lines = []
    total_images = 0
    total_removed = 0
    total_kept = 0

    for cls, img_paths in tqdm(by_class.items(), desc='Clustering by class'):
        dataset = ImageListDataset(img_paths, transform)
        feats, paths = extract_features(feat_extractor, dataset, args.batch_size, device)
        n = len(paths)
        total_images += n
        if n == 0:
            continue

        # 计算距离矩阵（cosine）；DBSCAN 也可以直接用 metric='cosine'
        # 为更可控，这里显式计算距离矩阵传给 fit
        try:
            dist_mx = cosine_distances(feats)
            db = DBSCAN(eps=args.eps, min_samples=args.min_samples, metric='precomputed')
            labels = db.fit_predict(dist_mx)
        except Exception:
            # 回退到内置度量方式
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
        copy_files(kept_paths, args.input_dir, args.output_keep_dir)
        copy_files(removed_paths, args.input_dir, args.output_removed_dir)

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