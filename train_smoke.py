"""抽烟检测模型微调脚本。

用法：
1. 从 Roboflow 下载 smoking-detection-dsg67 的 YOLO26/YOLOv11 格式数据集并解压：
   https://universe.roboflow.com/smokingcigarettecctv/smoking-detection-dsg67/dataset/3
2. （推荐）用同摄像头截图补充自己的数据，按 YOLO 格式标注：
   my_smoke_frames/images/*.jpg + my_smoke_frames/labels/*.txt（类别 0 = smoke）
3. 训练：
   python train_smoke.py --source <解压目录> --my-data my_smoke_frames
   python train_smoke.py --source <解压目录> --my-data my_smoke_frames --epochs 80 --imgsz 1280

类别映射：cigarette / smoke / smoking / cigar -> 0:smoke，face 类默认忽略。
训练完成后权重在 runs/detect/smoke_finetune/weights/best.pt，替换 best.pt 即可。
"""

import argparse
import os
import random
import shutil
import yaml

from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SMOKE_NAMES = ("cigarette", "smoke", "smoking", "cigar")


def resolve_path(base, value):
    return value if os.path.isabs(value) else os.path.join(base, value)


def label_dir_for(image_dir):
    parent = os.path.dirname(image_dir.rstrip("/\\"))
    candidate = os.path.join(parent, "labels")
    if os.path.isdir(candidate):
        return candidate
    replaced = image_dir.rstrip("/\\").replace("images", "labels")
    return replaced if os.path.isdir(replaced) else candidate


def build_class_map(names, keep_face):
    """返回 {原始类别索引: 新类别索引} 和新的类别名列表。"""
    normalized = {str(v).strip().lower(): int(k) for k, v in names.items()}
    new_names = []
    mapping = {}

    for candidate in SMOKE_NAMES:
        if candidate in normalized:
            mapping[normalized[candidate]] = 0
            new_names.append("smoke")
            break

    if keep_face and "face" in normalized:
        mapping[normalized["face"]] = len(new_names)
        new_names.append("face")

    if not new_names:
        raise ValueError(f"数据集中未找到烟相关类别，现有类别：{list(names.values())}")
    return mapping, new_names


def copy_split(image_dir, out_dir, split, mapping, my_data=False, subset=None):
    label_dir = label_dir_for(image_dir)
    out_images = os.path.join(out_dir, "images", split)
    out_labels = os.path.join(out_dir, "labels", split)
    os.makedirs(out_images, exist_ok=True)
    os.makedirs(out_labels, exist_ok=True)

    if subset is None:
        candidates = [
            os.path.join(r, fn)
            for r, _, fs in os.walk(image_dir)
            for fn in sorted(fs)
        ]
    else:
        candidates = list(subset)

    img_count = 0
    box_count = 0
    for src_img in candidates:
        fn = os.path.basename(src_img)
        if os.path.splitext(fn)[1].lower() not in IMAGE_EXTS:
            continue
        rel = os.path.relpath(src_img, image_dir)
        stem = os.path.splitext(rel)[0]
        src_lbl = os.path.join(label_dir, stem + ".txt")
        if not os.path.isfile(src_lbl):
            continue

        kept = []
        with open(src_lbl, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                old_cls = int(float(parts[0]))
                if my_data:
                    if old_cls != 0:
                        continue
                    new_cls = 0
                else:
                    if old_cls not in mapping:
                        continue
                    new_cls = mapping[old_cls]
                kept.append(" ".join([str(new_cls)] + parts[1:]))

        if not kept:
            continue
        dst_img = os.path.join(out_images, stem + os.path.splitext(fn)[1])
        os.makedirs(os.path.dirname(dst_img), exist_ok=True)
        shutil.copy2(src_img, dst_img)
        with open(os.path.join(out_labels, stem + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(kept) + "\n")
        img_count += 1
        box_count += len(kept)

    print(f"  {split}: {img_count} 张图, {box_count} 个标签框")
    return img_count


def prepare_dataset(source_dir, out_dir, my_data, keep_face):
    with open(os.path.join(source_dir, "data.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    names = cfg["names"]
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    mapping, new_names = build_class_map(names, keep_face)
    print(f"类别映射: {names} -> {new_names}")

    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    for split in ("train", "val", "test"):
        if split not in cfg:
            continue
        image_dir = resolve_path(source_dir, cfg[split])
        if os.path.isdir(image_dir):
            copy_split(image_dir, out_dir, split, mapping)

    if my_data:
        my_images = os.path.join(my_data, "images")
        if not os.path.isdir(my_images):
            raise ValueError(f"自己的数据目录缺少 images 子目录：{my_data}")
        files = sorted(
            os.path.join(r, fn)
            for r, _, fs in os.walk(my_images)
            for fn in fs
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS
        )
        random.Random(42).shuffle(files)
        n_val = max(1, int(len(files) * 0.2)) if len(files) >= 5 else 0
        print(f"追加自己的监控数据: {len(files) - n_val} 张 train, {n_val} 张 val")
        if files[:len(files) - n_val]:
            copy_split(my_images, out_dir, "train", mapping, my_data=True,
                       subset=files[:len(files) - n_val])
        if n_val:
            copy_split(my_images, out_dir, "val", mapping, my_data=True,
                       subset=files[len(files) - n_val:])

    yaml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "path": os.path.abspath(out_dir),
                "train": "images/train",
                "val": "images/val",
                "nc": len(new_names),
                "names": {i: n for i, n in enumerate(new_names)},
            },
            f,
            allow_unicode=True,
            sort_keys=False,
        )
    print(f"数据配置已生成：{yaml_path}")
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="抽烟检测模型微调")
    parser.add_argument("--source", help="Roboflow 导出的 YOLO 数据集根目录（含 data.yaml）")
    parser.add_argument("--my-data", help="自己标注的监控数据目录（images/ + labels/，类别 0=smoke）")
    parser.add_argument("--out-dir", default="smoke_dataset", help="整理后的数据集输出目录")
    parser.add_argument("--weights", default="best.pt", help="起始权重")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="auto", help="0 / cpu / auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--name", default="smoke_finetune")
    parser.add_argument("--keep-face", action="store_true", help="同时保留 face 类（用于两级检测）")
    args = parser.parse_args()

    if not args.source and not os.path.isfile(os.path.join(args.out_dir, "data.yaml")):
        raise SystemExit("请先 --source 指定 Roboflow 导出的 YOLO 数据集目录")

    data_yaml = (
        prepare_dataset(args.source, args.out_dir, args.my_data, args.keep_face)
        if args.source
        else os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_data.yaml")
    )

    import torch
    has_gpu = torch.cuda.is_available()
    device = 0 if args.device == "auto" and has_gpu else args.device
    if device == "auto" or device == "cpu":
        print("警告：当前使用 CPU 训练，速度很慢；建议上传到 Colab/Kaggle 用 T4 GPU 运行。")
        if args.workers > 0:
            args.workers = 0

    model = YOLO(args.weights, verbose=False)
    model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project="runs/detect",
        name=args.name,
        exist_ok=True,
    )
    print(f"训练完成，最佳权重：runs/detect/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
