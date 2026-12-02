import argparse
import os
import pandas as pd
from PIL import Image, ImageOps

# tqdm 进度条（不可用时降级为静默）
try:
    from tqdm import tqdm
except Exception:
    def tqdm(iterable, total=None, desc=None, unit=None):
        return iterable

# skimage 的 SSIM（不可用时提示安装）
try:
    from skimage.metrics import structural_similarity as _ssim
except Exception:
    _ssim = None


def compute_ssim(path_a: str, path_b: str, size: int = 384) -> float:
    if _ssim is None:
        raise RuntimeError("scikit-image 未安装，请先: pip install scikit-image")
    with Image.open(path_a) as ia:
        ia = ImageOps.exif_transpose(ia).convert('RGB')
    with Image.open(path_b) as ib:
        ib = ImageOps.exif_transpose(ib).convert('RGB')
    A = ia.resize((size, size), Image.BICUBIC)
    B = ib.resize((size, size), Image.BICUBIC)
    import numpy as np
    A = np.array(A)
    B = np.array(B)
    try:
        return float(_ssim(A, B, channel_axis=2, data_range=255))
    except TypeError:
        return float(_ssim(A, B, multichannel=True, data_range=255))


def postprocess(input_csv: str, output_csv: str, ssim_thresh: float = 0.92, img_size: int = 384):
    assert os.path.exists(input_csv), f"输入CSV不存在: {input_csv}"
    df = pd.read_csv(input_csv)
    if not {'path_a', 'path_b'}.issubset(df.columns):
        raise ValueError("CSV必须包含列: path_a, path_b")
    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc='计算SSIM', unit='对'):
        pa = str(row['path_a'])
        pb = str(row['path_b'])
        typ = str(row.get('type', ''))
        # 对于 cosine 类型，跳过 SSIM，直接保留到输出
        if typ == 'cosine':
            rows.append(dict(row))
            continue
        try:
            sscore = compute_ssim(pa, pb, size=img_size)
        except Exception:
            continue
        if sscore >= ssim_thresh:
            out = dict(row)
            out['ssim'] = sscore
            rows.append(out)
    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    print(f"写出 {len(out_df)} 条到 {output_csv}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--input_csv', type=str, required=True, help='dedup_pairs.csv 路径')
    ap.add_argument('--output_csv', type=str, default=r'd:\Aic\fg4060_proj\fg4060_outputs\dedup_pairs_ssim.csv')
    ap.add_argument('--ssim_thresh', type=float, default=0.92)
    ap.add_argument('--img_size', type=int, default=384)
    args = ap.parse_args()
    postprocess(args.input_csv, args.output_csv, args.ssim_thresh, args.img_size)