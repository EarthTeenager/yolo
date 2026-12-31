import sys
from ultralytics import YOLO

model = YOLO("best.pt", verbose=False)
def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "test.jpeg"
    results = model(source, conf=0.15, iou=0.50, imgsz=1280)

    # 需要保留的目标类别（抽烟检测）
    keep_cls = {"smoke"}

    for res in results:
        res.save()
        boxes = res.boxes
        if boxes is not None:
            cls_ids = boxes.cls.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            xyxy_list = boxes.xyxy.cpu().numpy()
            names = res.names
            for cid, conf, xyxy in zip(cls_ids, confs, xyxy_list):
                cls_name = names[int(cid)]
                if cls_name not in keep_cls:
                    continue
                x1,y1,x2,y2 = xyxy
                print(f"识别目标: {cls_name}, 置信度: {conf:.2f}, 坐标: [{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}]")

    print("✅ 识别完成，结果图片保存在 runs/detect/predict 文件夹")


if __name__ == '__main__':
    main()
