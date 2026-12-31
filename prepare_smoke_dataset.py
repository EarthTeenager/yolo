"""整理标注好的抽烟数据集：补空标签、按时间段划分 train/val、生成 smoke_data.yaml。

用法：
    python prepare_smoke_dataset.py
    python prepare_smoke_dataset.py --merge <另一个YOLO数据集目录>   # 可选：合并 Roboflow 公开数据
"""

import argparse
import os
import random
import shutil
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(image_dir):
    files = []
    for root, _, fs in os.walk(image_dir):
        for fn in fs:
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                files.append(os.path.join(root, fn))
    return sorted(files)


def copy_item(src_img, src_lbl, split, out_dir, prefix=""):
    stem = os.path.splitext(os.path.basename(src_img))[0]
    name = prefix + os.path.basename(src_img)
    dst_img = os.path.join(out_dir, "images", split, name)
    dst_lbl = os.path.join(out_dir, "labels", split, prefix + stem + ".txt")
    os.makedirs(os.path.dirname(dst_img), exist_ok=True)
    os.makedirs(os.path.dirname(dst_lbl), exist_ok=True)
    shutil.copy2(src_img, dst_img)

    kept = []
    if src_lbl and os.path.isfile(src_lbl):
        with open(src_lbl, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5 and int(float(parts[0])) == 0:
                    kept.append(" ".join(["0"] + parts[1:]))
    with open(dst_lbl, "w", encoding="utf-8") as f:
        if kept:
            f.write("\n".join(kept) + "\n")
    return bool(kept)


def main():
    parser = argparse.ArgumentParser(description="整理抽烟检测数据集")
    parser.add_argument("--source", default="smoke", help="图片与同名 .txt 标签所在目录")
    parser.add_argument("--out-dir", default="smoke_dataset", help="整理后输出目录")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例")
    parser.add_argument("--gap", type=int, default=5, help="train/val 边界跳过的帧数，避免相邻帧泄漏")
    parser.add_argument("--merge", help="可选：另一个 YOLO 数据集目录（含 images/train 等）")
    args = parser.parse_args()

    images = collect_images(args.source)
    if not images:
        raise SystemExit(f"未找到图片：{args.source}")

    if os.path.isdir(args.out_dir):
        shutil.rmtree(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    # 按文件名中的数字排序，避免相邻帧跨 train/val
    def frame_key(path):
        name = os.path.splitext(os.path.basename(path))[0]
        digits = "".join(ch for ch in name if ch.isdigit())
        return (int(digits) if digits else 0, name)

    images.sort(key=frame_key)

    def has_label(img):
        lbl = os.path.splitext(img)[0] + ".txt"
        if not os.path.isfile(lbl):
            return False
        with open(lbl, encoding="utf-8-sig") as f:
            return any(len(line.strip().split()) >= 5 for line in f if line.strip())

    pos = [p for p in images if has_label(p)]
    neg = [p for p in images if not has_label(p)]

    # 正、负样本各自按帧序号分段划分，保证 val 里也有正样本可算 mAP
    n_pos_val = max(1, int(len(pos) * args.val_ratio)) if len(pos) >= 5 else 0
    n_neg_val = int(len(neg) * args.val_ratio)
    gap = min(args.gap, max(0, len(pos) - n_pos_val - 1), max(0, len(neg) - n_neg_val - 1))

    train_pos = pos[:len(pos) - n_pos_val - gap]
    val_pos = pos[len(pos) - n_pos_val:]
    train_neg = neg[:len(neg) - n_neg_val - gap]
    val_neg = neg[len(neg) - n_neg_val:]
    train_imgs = train_pos + train_neg
    val_imgs = val_pos + val_neg

    print(f"自己的数据：{len(images)} 张 -> train {len(train_imgs)} 张, val {len(val_imgs)} 张")
    print(f"分层划分：正样本 train {len(train_pos)} / val {len(val_pos)}，"
          f"负样本 train {len(train_neg)} / val {len(val_neg)}，边界各跳过 {gap} 张")

    pos_train = pos_val = 0
    for img in train_imgs:
        lbl = os.path.splitext(img)[0] + ".txt"
        pos_train += copy_item(img, lbl, "train", args.out_dir)
    for img in val_imgs:
        lbl = os.path.splitext(img)[0] + ".txt"
        pos_val += copy_item(img, lbl, "val", args.out_dir)
    print(f"已写入正样本标签：train {pos_train} 张, val {pos_val} 张；其余为空标签（负样本）")

    if args.merge:
        for split in ("train", "val"):
            src_img_dir = os.path.join(args.merge, "images", split)
            if not os.path.isdir(src_img_dir):
                continue
            cnt = 0
            for img in collect_images(src_img_dir):
                rel = os.path.relpath(img, src_img_dir)
                lbl = os.path.join(args.merge, "labels", split, os.path.splitext(rel)[0] + ".txt")
                prefix = "merged_" + split.replace("/", "_") + "_"
                copy_item(img, lbl, split, args.out_dir, prefix=prefix)
                cnt += 1
            print(f"合并 {args.merge} {split}: {cnt} 张")

    yaml_path = os.path.join(args.out_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "path": os.path.abspath(args.out_dir),
                "train": "images/train",
                "val": "images/val",
                "nc": 1,
                "names": {0: "smoke"},
            },
            f,
            allow_unicode=True,
            sort_keys=False,
        )
    print(f"数据集配置：{yaml_path}")


if __name__ == "__main__":
    main()
