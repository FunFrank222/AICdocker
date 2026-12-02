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
    # 仅读头拿尺寸，避免 exif 转向导致整图解码
    try:
        with Image.open(path) as im:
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

def is_bad_image(path: Path, entropy_thresh: float, max_pixels: int = 50_000_000) -> bool:
    area = image_area(str(path))
    if area <= 0:
        return True
    # 新增：超大图直接判坏，避免直方图内存爆炸
    if area > max_pixels:
        return True
    try:
        with Image.open(str(path)) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            hist = np.array(im.histogram(), dtype=np.float64)
            p = hist / (hist.sum() + 1e-12)
            p = p[p > 0]
            ent = float(-(p * np.log2(p)).sum())
            return ent < entropy_thresh
    except Exception:
        return True


def check_and_copy_bad(fp: Path, cls: str, b_cls_dir: Path, entropy_thresh: float, max_pixels: int = 50_000_000):
    if is_bad_image(fp, entropy_thresh, max_pixels=max_pixels):
        dst = ensure_unique_path(b_cls_dir / fp.name)
        try:
            shutil.copy2(fp, dst)
        except Exception:
            pass
        return True, str(fp)
    return False, str(fp)

def collect_images(root: Path):
    # 支持两种布局：<root>/<0000..> 或 <root>/train/<0000..>
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    level1_dirs = [p for p in root.iterdir() if p.is_dir()]
    train_dir = next((d for d in level1_dirs if d.name.lower() == 'train'), None)
    class_dirs = [p for p in (train_dir.iterdir() if train_dir else level1_dirs) if p.is_dir()]
    for cls_dir in sorted(class_dirs):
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
    ap.add_argument('--input_root', type=str, default=r'/root/data/webfg5000/webinat5000_train')
    ap.add_argument('--output_root', type=str, default='/root/data/webfg5000')
    ap.add_argument('--entropy_thresh', type=float, default=4.0)
    ap.add_argument('--eps', type=float, default=0.22)
    ap.add_argument('--min_samples', type=int, default=8)
    ap.add_argument('--min_cluster_size', type=int, default=8)
    ap.add_argument('--batch_size', type=int, default=0)
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--num_workers', type=int, default=16)
    ap.add_argument('--precision', type=str, default='fp16')  # 可改为 'bf16' 如需
    ap.add_argument('--use_compile', action='store_true', default=True)
    ap.add_argument('--auto_batch', action='store_true', default=False, help='根据GPU显存自适应选择batch_size')
    ap.add_argument('--probe_csv', type=str, default='')
    ap.add_argument('--anom_csv', type=str, default='')
    ap.add_argument('--conf_noise_thresh', type=float, default=0.025)
    ap.add_argument('--knn_noise_thresh', type=float, default=5.0)
    ap.add_argument('--noise_groups', type=str, default='0.025,5;0.05,6.5;0.0125,4')
    ap.add_argument('--cpu_workers', type=int, default=os.cpu_count())
    # 为避免超大图导致 OOM，新增阈值参数
    ap.add_argument('--max_pixels', type=int, default=50_000_000, help='超过该像素直接判坏，避免内存爆炸')
    # 新增：聚类阶段的设备选择，与命令使用一致
    ap.add_argument('--cluster_device', type=str, default='cuda')
    args = ap.parse_args()

    # 关闭 Pillow 的 DecompressionBombWarning（不影响算法，仅关闭警告）
    import warnings
    from PIL import ImageFile
    Image.MAX_IMAGE_PIXELS = None
    ImageFile.LOAD_TRUNCATED_IMAGES = True  # 允许加载截断图片，避免个别异常中断
    warnings.simplefilter('ignore', Image.DecompressionBombWarning)

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    # 关键：输入路径存在性检查，避免后续静默失败
    input_root = Path(args.input_root)
    if not input_root.exists() or not input_root.is_dir():
        raise FileNotFoundError(f"输入路径不存在或非目录: {input_root}")
    input_train = input_root  # 直接使用已去重数据集
    output_root = Path(args.output_root)
    ensure_dir(output_root)
    input_train = input_root
    # 修正：根据是否存在 train 选择类目录
    level1_dirs = [p for p in input_train.iterdir() if p.is_dir()]
    train_dir = next((d for d in level1_dirs if d.name.lower() == 'train'), None)
    class_dirs = [p for p in (train_dir.iterdir() if train_dir else level1_dirs) if p.is_dir()]
    input_classes = sorted([p.name for p in class_dirs])
    # 修正：坏图直接放 bad_5000/<类号>
    bad_dir = output_root / 'bad_5000'
    keep_dir = output_root / 'keep_5000'
    removed_dir = output_root / 'removed_5000'
    ensure_dir(bad_dir); ensure_dir(keep_dir); ensure_dir(removed_dir)

    from concurrent.futures import ThreadPoolExecutor, as_completed
    from tqdm import tqdm

    futures = []
    # 新增：初始化统计变量，避免 UnboundLocalError
    bad_paths = []
    total = 0
    good_cnt = 0
    bad_cnt = 0
    total_files_expected = 0
    with ThreadPoolExecutor(max_workers=args.cpu_workers) as ex:
        for cls, files in collect_images(input_train):
            b_cls_dir = ensure_dir(bad_dir / cls)  # 坏图按类别子目录写入
            for fp in files:
                futures.append(ex.submit(check_and_copy_bad, fp, cls, b_cls_dir, args.entropy_thresh))
                total_files_expected += 1
        pbar = tqdm(total=total_files_expected, desc='质量筛查(CPU)', unit='图', mininterval=0.5)
        for fut in as_completed(futures):
            is_bad, p = fut.result()
            total += 1
            if is_bad:
                bad_paths.append(p)
                bad_cnt += 1
            else:
                good_cnt += 1
            pbar.update(1)
        pbar.close()

    summary_path = output_root / f'quality_summary_unique_{ts}.txt'
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f'Input: {str(input_train)}\n')
        f.write(f'Entropy thresh: {args.entropy_thresh}\n')
        f.write(f'Total images: {total}, good: {good_cnt}, bad: {bad_cnt}\n')
        f.write(f'Bad output: {str(bad_dir)}\n')

    # 关键：排除清单路径规范化，确保聚类阶段匹配一致
    exclude_list_path = output_root / 'exclude_bad_paths.txt'
    with open(exclude_list_path, 'w', encoding='utf-8') as f:
        for p in bad_paths:
            f.write(os.path.normpath(p) + '\n')

    if args.probe_csv and args.anom_csv and os.path.exists(args.probe_csv) and os.path.exists(args.anom_csv):
        probe = load_probe_csv(args.probe_csv)
        anom = load_anom_csv(args.anom_csv)
        df = probe.merge(anom[['path', 'knn_dist']], on='path', how='inner')

        noise_root = removed_dir
        bad_root = bad_dir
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
            isbad = (area <= 0) or (entropy < args.entropy_thresh)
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
            if is_bad_image(Path(str(p)), args.entropy_thresh):
                cls = path_to_class.get(str(p), 'unknown')
                cls_dir = ensure_dir(bad_dir / str(cls))
                dst = ensure_unique_path(cls_dir / Path(str(p)).name)
                try:
                    shutil.copy2(str(p), dst)
                    bad_cnt_probe += 1
                except Exception:
                    pass

        print(f"[Probe/Anom] Copied noise: {noise_cnt}, bad: {bad_cnt_probe} -> bad={bad_dir}, removed={removed_dir}")
    else:
        print("[Probe/Anom] 未提供或找不到 probe/anomaly CSV，跳过该步骤")

    # 启动聚类（强制使用 GPU）
    cluster_script = Path(__file__).parent / 'clean_webfg5000_cluster.py'
    cmd = [
        sys.executable,
        str(cluster_script),
        '--input-dir', str(input_train),
        '--output-keep-dir', str(keep_dir),
        '--output-removed-dir', str(removed_dir),
        '--eps', str(args.eps),
        '--min-samples', str(args.min_samples),
        '--min-cluster-size', str(args.min_cluster_size),
        '--batch-size', str(args.batch_size),
        '--device', args.cluster_device,
        '--num-workers', str(args.num_workers),
        '--precision', args.precision,
        '--exclude-list', str(exclude_list_path),
        '--cpu-workers', str(args.cpu_workers),
    ]
    if args.use_compile:
        cmd.append('--use-compile')
    if args.auto_batch or (args.batch_size <= 0):
        cmd.append('--auto-batch')
    subprocess.run(cmd, check=True)

    # 聚类后：保证 keep_5000 中为所有输入类别创建子目录（即使为空）
    try:
        for cls_name in input_classes:
            ensure_dir(keep_dir / cls_name)
    except Exception:
        pass

    # 新增：保证 bad_5000 下拥有 0000..4999 的完整子目录（即使为空）
    try:
        for i in range(5000):
            ensure_dir(bad_dir / f'{i:04d}')
    except Exception:
        pass

    # 聚类后：保证 removed_5000 中拥有 0000..4999 的完整子目录（即使为空）
    try:
        for i in range(5000):
            ensure_dir(removed_dir / f'{i:04d}')
    except Exception:
        pass

    # 输出空文件夹列表（记录 keep_5000 下哪些类别为空，便于人工介入）
    empty_list_txt = output_root / f'empty_keep_folders_{ts}.txt'
    try:
        empty_classes = []
        for cls_name in input_classes:
            cls_dir = keep_dir / cls_name
            has_files = any(fp.is_file() for fp in cls_dir.rglob('*'))
            if not has_files:
                empty_classes.append(cls_name)
        with open(empty_list_txt, 'w', encoding='utf-8') as f:
            for cls in empty_classes:
                f.write(cls + '\n')
    except Exception:
        pass

    # 新增：输出 empty_removed_folders_{ts}.txt（记录 removed_5000 下 0000..4999 的空目录）
    empty_removed_txt = output_root / f'empty_removed_folders_{ts}.txt'
    try:
        empty_removed = []
        for i in range(5000):
            cls_dir = removed_dir / f'{i:04d}'
            has_files = any(fp.is_file() for fp in cls_dir.rglob('*'))
            if not has_files:
                empty_removed.append(f'{i:04d}')
        with open(empty_removed_txt, 'w', encoding='utf-8') as f:
            for cls in empty_removed:
                f.write(cls + '\n')
    except Exception:
        pass

    print('[Done]')
    print(f'Bad images -> {str(bad_dir)}')
    print(f'Cluster keep -> {str(keep_dir)}')
    print(f'Cluster removed -> {str(removed_dir)}')
    print(f'Empty keep classes list -> {str(empty_list_txt)}')
    print(f'Empty removed classes list -> {str(empty_removed_txt)}')
    print(f'Reports saved under: {os.path.dirname(str(input_train))}')


if __name__ == '__main__':
    main()