import argparse
import os
import sys
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

from PIL import Image, ImageOps
import pandas as pd
import numpy as np


def image_area(path: str) -> int:
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            return im.size[0] * im.size[1]
    except Exception:
        return -1

def image_entropy(path: str) -> float:
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            hist = np.array(im.histogram(), dtype=np.float64)
            p = hist / (hist.sum() + 1e-12)
            p = p[p > 0]
            return float(-(p * np.log2(p)).sum())
    except Exception:
        return 0.0

def is_bad_image(path: Path, min_area: int, entropy_thresh: float) -> bool:
    area = image_area(str(path))
    if area <= 0:
        return True
    if area < min_area:
        return True
    ent = image_entropy(str(path))
    if ent < entropy_thresh:
        return True
    return False


def collect_images(root: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for cls_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        files = [p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts]
        yield cls_dir.name, files


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
    return p

def ensure_unique_path(dst: Path) -> Path:
    if not dst.exists():
        return dst
    stem, suffix = dst.stem, dst.suffix
    parent = dst.parent
    i = 1
    while True:
        cand = parent / f"{stem}_dup{i}{suffix}"
        if not cand.exists():
            return cand
        i += 1

def load_probe_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"probe_csv 不存在: {path}")
    df = pd.read_csv(path)
    need = {"path", "class", "conf"}
    if not need.issubset(df.columns):
        raise ValueError(f"probe_csv 缺少必要列: {need}")
    return df[["path", "class", "conf"]]

def load_anom_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"anom_csv 不存在: {path}")
    df = pd.read_csv(path)
    need = {"path", "class", "knn_dist"}
    if not need.issubset(df.columns):
        raise ValueError(f"anom_csv 缺少必要列: {need}")
    return df[["path", "class", "knn_dist"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input_root', type=str, default=r'd:\全球校园人工智能算法大赛\webfg400_train(unique)')
    ap.add_argument('--output_root', type=str, default=r'd:\全球校园人工智能算法大赛\webfg400_train_clean')
    ap.add_argument('--min_img_area', type=int, default=8192)
    ap.add_argument('--entropy_thresh', type=float, default=4.5)
    ap.add_argument('--eps', type=float, default=0.22)
    ap.add_argument('--min_samples', type=int, default=8)
    ap.add_argument('--min_cluster_size', type=int, default=8)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--probe_csv', type=str, default='')
    ap.add_argument('--anom_csv', type=str, default='')
    ap.add_argument('--conf_noise_thresh', type=float, default=0.025)
    ap.add_argument('--knn_noise_thresh', type=float, default=5.0)
    ap.add_argument('--noise_groups', type=str, default='0.025,5;0.05,6.5;0.0125,4')
    args = ap.parse_args()

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    input_root = Path(args.input_root)
    input_train = input_root / 'train' if (input_root / 'train').exists() else input_root

    output_root = Path(args.output_root)
    ensure_dir(output_root)

    quarantine_dir = output_root / f'bad_unique_{ts}'
    cleaned_input_dir = output_root / f'unique_clean_input_{ts}' / 'train'
    ensure_dir(quarantine_dir)
    ensure_dir(cleaned_input_dir)

    total, bad_cnt, good_cnt = 0, 0, 0

    for cls, files in collect_images(input_train):
        q_cls_dir = ensure_dir(quarantine_dir / cls)
        c_cls_dir = ensure_dir(cleaned_input_dir / cls)
        for fp in files:
            total += 1
            if is_bad_image(fp, args.min_img_area, args.entropy_thresh):
                dst = ensure_unique_path(q_cls_dir / fp.name)
                try:
                    shutil.copy2(fp, dst)
                except Exception:
                    pass
                bad_cnt += 1
            else:
                dst = ensure_unique_path(c_cls_dir / fp.name)
                try:
                    shutil.copy2(fp, dst)
                except Exception:
                    pass
                good_cnt += 1

    summary_path = output_root / f'quality_summary_unique_{ts}.txt'
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f'Input: {str(input_train)}\n')
        f.write(f'Min image area: {args.min_img_area}\n')
        f.write(f'Entropy thresh: {args.entropy_thresh}\n')
        f.write(f'Total images: {total}, good: {good_cnt}, bad: {bad_cnt}\n')
        f.write(f'Bad output: {str(quarantine_dir)}\n')
        f.write(f'Cleaned input copy: {str(cleaned_input_dir.parent)}\n')

    if args.probe_csv and args.anom_csv and os.path.exists(args.probe_csv) and os.path.exists(args.anom_csv):
        probe = load_probe_csv(args.probe_csv)
        anom = load_anom_csv(args.anom_csv)
        df = probe.merge(anom[['path', 'knn_dist']], on='path', how='inner')

        noise_root = output_root / f'noise_{ts}'
        bad_root = output_root / f'bad_{ts}'
        ensure_dir(noise_root)
        ensure_dir(bad_root)

        groups = []
        if getattr(args, 'noise_groups', None):
            for seg in str(args.noise_groups).split(';'):
                seg = seg.strip()
                if not seg:
                    continue
                parts = seg.split(',')
                if len(parts) != 2:
                    continue
                try:
                    c = float(parts[0]); k = float(parts[1])
                    groups.append((c, k))
                except Exception:
                    pass
        if groups:
            noise_mask = False
            for c, k in groups:
                noise_mask = noise_mask | ((df['conf'] < c) & (df['knn_dist'] > k))
        else:
            noise_mask = (df['conf'] < args.conf_noise_thresh) & (df['knn_dist'] > args.knn_noise_thresh)
        noise_df = df[noise_mask]

        noise_cnt = 0
        for _, r in noise_df.iterrows():
            cls = r['class']
            p = r['path']
            cls_dir = ensure_dir(noise_root / str(cls))
            dst = ensure_unique_path(cls_dir / Path(p).name)
            try:
                shutil.copy2(p, dst)
                noise_cnt += 1
            except Exception:
                pass

        path_to_class = {}
        for _, r in probe.iterrows():
            path_to_class[str(r['path'])] = str(r['class'])
        for _, r in anom.iterrows():
            path_to_class.setdefault(str(r['path']), str(r['class']))
        all_paths = pd.unique(pd.concat([probe['path'], anom['path']], ignore_index=True))

        quality_rows = []
        for p in all_paths:
            area = image_area(str(p))
            entropy = image_entropy(str(p))
            isbad = (area < 0) or (area < args.min_img_area) or (entropy < args.entropy_thresh)
            quality_rows.append({
                'path': str(p),
                'class': path_to_class.get(str(p), 'unknown'),
                'area': int(area),
                'entropy': float(entropy),
                'is_bad': bool(isbad),
            })
        quality_df = pd.DataFrame(quality_rows)
        quality_csv = output_root / f'image_quality_{ts}.csv'
        quality_df.to_csv(quality_csv, index=False)

        bad_cnt_probe = 0
        for p in all_paths:
            if is_bad_image(Path(str(p)), args.min_img_area, args.entropy_thresh):
                cls = path_to_class.get(str(p), 'unknown')
                cls_dir = ensure_dir(bad_root / str(cls))
                dst = ensure_unique_path(cls_dir / Path(str(p)).name)
                try:
                    shutil.copy2(str(p), dst)
                    bad_cnt_probe += 1
                except Exception:
                    pass

        print(f"[Probe/Anom] Copied noise: {noise_cnt}, bad: {bad_cnt_probe} -> {output_root}")
    else:
        print("[Probe/Anom] 未提供或找不到 probe/anomaly CSV，跳过该步骤")

    keep_dir = output_root / f'cluster_keep_{ts}'
    removed_dir = output_root / f'cluster_removed_{ts}'
    ensure_dir(keep_dir)
    ensure_dir(removed_dir)

    cluster_script = Path(__file__).parent / 'clean_webfg400_cluster.py'
    cmd = [
        sys.executable,
        str(cluster_script),
        '--input-dir', str(cleaned_input_dir),
        '--output-keep-dir', str(keep_dir),
        '--output-removed-dir', str(removed_dir),
        '--eps', str(args.eps),
        '--min-samples', str(args.min_samples),
        '--min-cluster-size', str(args.min_cluster_size),
        '--batch-size', str(args.batch_size),
        '--device', args.device,
    ]

    subprocess.run(cmd, check=True)

    # 保留空类别文件夹：若某类全部被删除，则在 keep_dir 下创建空目录
    try:
        for cls_dir in sorted([p for p in cleaned_input_dir.iterdir() if p.is_dir()]):
            ensure_dir(keep_dir / cls_dir.name)
    except Exception:
        pass

    report_src = cleaned_input_dir.parent / 'cluster_report.csv'
    summary_src = cleaned_input_dir.parent / 'cluster_summary.txt'
    if report_src.exists():
        shutil.copy2(report_src, output_root / f'cluster_report_{ts}.csv')
    if summary_src.exists():
        shutil.copy2(summary_src, output_root / f'cluster_summary_{ts}.txt')

    print('[Done]')
    print(f'Bad images moved to: {str(quarantine_dir)}')
    print(f'Cleaned input copied to: {str(cleaned_input_dir.parent)}')
    print(f'Cluster keep: {str(keep_dir)}')
    print(f'Cluster removed: {str(removed_dir)}')
    print(f'Report copies (timestamped) saved under: {str(output_root)}')


if __name__ == '__main__':
    main()