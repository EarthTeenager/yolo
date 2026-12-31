import cv2
import json
import os
from ultralytics import YOLO

# ========== 配置区 ==========
MODEL_PATH = "best.pt"
VIDEO_PATH = "test_video.mp4"   # 替换成你的本地视频路径
FRAME_SKIP = 1                  # 每帧推理，避免漏掉短暂出现的烟
CONF_THRESH = 0.15
IOU_THRESH = 0.45
KEEP_CLS = {"smoke"}

OUTPUT_FRAME_DIR = "output_frames"
OUTPUT_VIDEO_PATH = "output_ai_video.mp4"
FPS = 25                        # 输出视频帧率，可根据原视频调整
# ============================

model = YOLO(MODEL_PATH, verbose=False)


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise Exception(f"视频打开失败：{VIDEO_PATH}")

    # 获取原视频宽高
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 创建输出目录
    os.makedirs(OUTPUT_FRAME_DIR, exist_ok=True)

    # 视频写入器
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(
        OUTPUT_VIDEO_PATH,
        fourcc,
        FPS,
        (width, height)
    )

    frame_count = 0
    saved_frame_index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("===== 视频播放结束 =====")
            break

        frame_count += 1

        # 跳帧：不是每一帧都跑推理
        if frame_count % FRAME_SKIP != 0:
            continue

        # ByteTrack跟踪
        results = model.track(
            frame,
            conf=CONF_THRESH,
            iou=IOU_THRESH,
            imgsz=1280,
            persist=True,
            verbose=False
        )

        for res in results:
            if res.boxes is None or res.boxes.id is None:
                # 即使没有目标，也保存原图并写入视频，避免画面断层
                saved_frame_index += 1
                frame_name = f"frame_{saved_frame_index:06d}.jpg"
                frame_path = os.path.join(OUTPUT_FRAME_DIR, frame_name)
                cv2.imwrite(frame_path, frame)
                video_writer.write(frame)

                payload = {
                    "frame_idx": frame_count,
                    "saved_frame": frame_name,
                    "detections": []
                }
                print(json.dumps(payload, ensure_ascii=False))
                continue

            ids = res.boxes.id.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            boxes = res.boxes.xyxy.cpu().numpy()
            names = res.names

            det_list = []
            for tid, cid, conf, box in zip(ids, cls_ids, confs, boxes):
                cls_name = names[int(cid)]
                if cls_name not in KEEP_CLS:
                    continue
                x1, y1, x2, y2 = box
                det_list.append({
                    "track_id": int(tid),
                    "class": cls_name,
                    "conf": float(conf),
                    "xyxy": [float(x1), float(y1), float(x2), float(y2)]
                })

            # 控制台输出识别结果
            payload = {
                "frame_idx": frame_count,
                "detections": det_list
            }
            print(json.dumps(payload, ensure_ascii=False))

            # 生成带框画面
            annotated_img = res.plot()

            # 保存识别图片
            saved_frame_index += 1
            frame_name = f"frame_{saved_frame_index:06d}.jpg"
            frame_path = os.path.join(OUTPUT_FRAME_DIR, frame_name)
            cv2.imwrite(frame_path, annotated_img)

            # 写入AI视频
            video_writer.write(annotated_img)

            # 可视化预览
            cv2.imshow("YOLO Track Preview", annotated_img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cap.release()
                video_writer.release()
                cv2.destroyAllWindows()
                exit()

    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()

    print(f"===== 识别图片已保存到：{OUTPUT_FRAME_DIR} =====")
    print(f"===== AI视频已保存到：{OUTPUT_VIDEO_PATH} =====")


if __name__ == "__main__":
    main()
