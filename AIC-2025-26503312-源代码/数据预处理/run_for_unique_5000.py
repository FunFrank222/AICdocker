import os
import sys
import argparse
import pandas as pd
from pathlib import Path
from PIL import Image, ImageOps
import shutil

# 允许相对导入清洗模块
CUR_DIR = Path(__file__).parent
sys.path.append(str(CUR_DIR))

# 导入已有清洗步骤
import dedup  # 类内重复候选生成（pHash + Cosine）
import postprocess_ssim  # 对候选对做SSIM复核


def image_area(path: str) -> int:
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            return im.size[0] * im.size[1]
    except Exception:
        return -1


def ensure_unique_path(dst_path: Path) -> Path:
    if not dst_path.exists():
        return dst_path
    stem, suffix = dst_path.stem, dst_path.suffix
    parent = dst_path.parent
    i = 1
    while True:
        cand = parent / f"{stem}_dup{i}{suffix}"
        if not cand.exists():
            return cand
        i += 1


def move_duplicates(csv_path: str, quarantine_root: str, keep_strategy: str = "larger", dry_run: bool = True) -> dict:
    """
    根据经过SSIM过滤的CSV移动重复样本到隔离目录。
    默认保留分辨率更大的一个（keep_strategy='larger'），
    将另一个移动到 quarantine/<class>/ 下。
    """
    df = pd.read_csv(csv_path)
    stats = {"total_pairs": len(df), "moved": 0, "skipped": 0}
    qroot = Path(quarantine_root)
    qroot.mkdir(parents=True, exist_ok=True)

    for _, row in df.iterrows():
        cls = str(row.get("class", "unknown"))
        pa = str(row["path_a"])  # 保留候选之一
        pb = str(row["path_b"])  # 另一候选
        if not (os.path.exists(pa) and os.path.exists(pb)):
            stats["skipped"] += 1
            continue
        # 选择保留谁
        to_keep, to_move = pa, pb
        if keep_strategy == "larger":
            aa, ab = image_area(pa), image_area(pb)
            if ab > aa:
                to_keep, to_move = pb, pa
        elif keep_strategy == "b":
            to_keep, to_move = pb, pa
        else:  # 默认保留A
            to_keep, to_move = pa, pb

        dest_dir = qroot / cls
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = ensure_unique_path(dest_dir / Path(to_move).name)

        if dry_run:
            stats["moved"] += 1  # 统计预期移动量
            continue
        try:
            shutil.move(to_move, dest_path)
            stats["moved"] += 1
        except Exception:
            stats["skipped"] += 1
    return stats


def main():
    # 参数解析区（argparse）
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_dir', type=str, default='/root/data/webfg5000/webinat5000_train/train')
    ap.add_argument('--outputs', type=str, default='/root/fg4060_proj/outputs')
    ap.add_argument('--quarantine', type=str, default='/root/data/webfg5000/quarantine')
    ap.add_argument('--phash_thresh', type=int, default=3)
    # 将默认值从 0.99 改为 0.995
    ap.add_argument('--cos_thresh', type=float, default=0.995)
    ap.add_argument('--ssim_thresh', type=float, default=0.92)
    ap.add_argument('--img_size', type=int, default=384)
    ap.add_argument('--keep_strategy', type=str, default='larger', choices=['larger','a','b'])
    ap.add_argument('--dry_run', action='store_true', help='仅统计不移动')
    # 该脚本主要 CPU/IO，GPU参数意义不大；如需要并行度可加：
    ap.add_argument('--num_workers', type=int, default=16)
    args = ap.parse_args()

    outputs = Path(args.outputs)
    outputs.mkdir(parents=True, exist_ok=True)
    dedup_csv = str(outputs / 'dedup_pairs.csv')
    ssim_csv = str(outputs / 'dedup_pairs_ssim.csv')

    # 1) 生成候选重复（类内）：pHash<=阈值 或 Cosine>=阈值
    print(f"[1/4] 生成候选对: phash<= {args.phash_thresh}, cos>= {args.cos_thresh}")
    dedup.dedup(args.train_dir, dedup_csv, args.phash_thresh, args.cos_thresh, args.img_size)

    # 2) SSIM复核过滤
    print(f"[2/4] SSIM复核: ssim>= {args.ssim_thresh}")
    postprocess_ssim.postprocess(dedup_csv, ssim_csv, args.ssim_thresh, args.img_size)

    # 3) 移动重复到隔离目录（默认dry-run统计）
    print(f"[3/4] 隔离重复到: {args.quarantine} (策略={args.keep_strategy}, dry_run={args.dry_run})")
    stats = move_duplicates(ssim_csv, args.quarantine, keep_strategy=args.keep_strategy, dry_run=args.dry_run)
    print(f"候选总数={stats['total_pairs']}, 预期/已移动={stats['moved']}, 跳过={stats['skipped']}")
    # 去除训练阶段调用，至此完成去重
    return
    print("[4/4] 启动训练：/root/python/train.py")
    subprocess.run(['python', '/root/python/train.py'], check=True)


if __name__ == '__main__':
    main()