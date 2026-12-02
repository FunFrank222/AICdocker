import json
import csv
import os

def main():
    json_path = "/root/swinbase/checkpoints/cluster_keep_best/predictions.json"
    out_path = "/root/swinbase/checkpoints/cluster_keep_best/submission.csv"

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