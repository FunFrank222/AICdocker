import json
import csv
import os
import pandas as pd


def main():
    import os, json
    import pandas as pd

    # 使用与推理一致的默认目录，可通过环境变量覆盖
    checkpoint_dir = os.getenv("CHECKPOINT_DIR", "/root/swinbase/checkpoints/good_by45")
    json_path = os.path.join(checkpoint_dir, "predictions.json")

    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"predictions.json 未找到: {json_path}")

    with open(json_path, "r") as f:
        predictions = json.load(f)

    # 转为 DataFrame，按文件名排序；类别补齐为4位（前导0），且不输出表头
    rows = [{"filename": fn, "predicted_class": f"{int(cls):04d}"} for fn, cls in predictions.items()]
    df = pd.DataFrame(rows).sort_values("filename")

    csv_path = os.path.join(checkpoint_dir, "predictions.csv")
    df.to_csv(csv_path, index=False, header=False)
    print(f"CSV结果已保存到 {csv_path}，共 {len(df)} 行")

    out_path = os.path.join(checkpoint_dir, "submission.csv")

    if not os.path.exists(json_path):
        raise FileNotFoundError(f"predictions.json 未找到: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        preds = json.load(f)

    # preds 预期为 {filename(str): label(int or str)} 的字典
    # 为稳妥，按文件名排序，生成稳定输出
    items = sorted(preds.items(), key=lambda x: x[0])

    # 写出为 CSV，两列：文件名, 四位数字类别（不足四位前面补0）
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for filename, label in items:
            label_str = str(label).strip()
            # 仅保留数字字符，防止出现意外空格/换行
            label_str = "".join(ch for ch in label_str if ch.isdigit())
            writer.writerow([filename, label_str.zfill(4)])

    print(f"已写出 {len(items)} 行到 {out_path}")


if __name__ == "__main__":
    main()