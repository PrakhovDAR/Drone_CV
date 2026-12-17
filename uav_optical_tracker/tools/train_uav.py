from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def _box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float64)

    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 1e-9, inter / union, 0.0)


def _load_yolo_gt_boxes(label_path: Path, img_w: int, img_h: int) -> Tuple[np.ndarray, np.ndarray]:
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.int64)

    boxes: List[List[float]] = []
    classes: List[int] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, w, h = map(float, parts[1:5])
        x1 = (xc - 0.5 * w) * img_w
        y1 = (yc - 0.5 * h) * img_h
        x2 = (xc + 0.5 * w) * img_w
        y2 = (yc + 0.5 * h) * img_h
        boxes.append([x1, y1, x2, y2])
        classes.append(cls_id)

    if not boxes:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    return np.asarray(boxes, dtype=np.float64), np.asarray(classes, dtype=np.int64)


def evaluate_small_objects(
    model,
    images_dir: Path,
    labels_dir: Path,
    imgsz: int = 640,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.50,
    small_max_px: float = 32.0,
) -> Dict[str, float]:
    
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_paths = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in exts)

    tp_all = fp_all = fn_all = 0
    tp_small = fn_small = 0
    total_small_gt = 0

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        scale = imgsz / float(max(h, w))

        rel = img_path.relative_to(images_dir)
        lbl_path = (labels_dir / rel).with_suffix(".txt")
        gt_boxes, gt_cls = _load_yolo_gt_boxes(lbl_path, w, h)

        # Определяем, какие GT попадают в категорию малых объектов в масштабе imgsz
        if len(gt_boxes) > 0:
            gt_sizes_scaled = np.maximum(
                gt_boxes[:, 2] - gt_boxes[:, 0],
                gt_boxes[:, 3] - gt_boxes[:, 1],
            ) * scale
            is_small_gt = gt_sizes_scaled <= small_max_px
            total_small_gt += int(np.sum(is_small_gt))
        else:
            is_small_gt = np.zeros((0,), dtype=bool)

        preds = model.predict(source=img, imgsz=imgsz, conf=conf_thresh, verbose=False)[0]
        if preds.boxes is not None and len(preds.boxes) > 0:
            pred_boxes = preds.boxes.xyxy.cpu().numpy().astype(np.float64)
            pred_cls = preds.boxes.cls.cpu().numpy().astype(np.int64)
            pred_conf = preds.boxes.conf.cpu().numpy().astype(np.float64)
            order = np.argsort(-pred_conf)
            pred_boxes, pred_cls = pred_boxes[order], pred_cls[order]
        else:
            pred_boxes = np.zeros((0, 4), dtype=np.float64)
            pred_cls = np.zeros((0,), dtype=np.int64)

        matched_gt = np.zeros((len(gt_boxes),), dtype=bool)
        iou_mat = _box_iou_matrix(pred_boxes, gt_boxes)

        for p_idx in range(len(pred_boxes)):
            if len(gt_boxes) == 0:
                fp_all += 1
                continue
            same_cls = (gt_cls == pred_cls[p_idx]) & (~matched_gt)
            if not np.any(same_cls):
                fp_all += 1
                continue
            ious = np.where(same_cls, iou_mat[p_idx], -1.0)
            best_gt = int(np.argmax(ious))
            if ious[best_gt] >= iou_thresh:
                matched_gt[best_gt] = True
                tp_all += 1
                if is_small_gt[best_gt]:
                    tp_small += 1
            else:
                fp_all += 1

        unmatched = ~matched_gt
        fn_all += int(np.sum(unmatched))
        fn_small += int(np.sum(unmatched & is_small_gt))

    prec_all = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0.0
    rec_all = tp_all / (tp_all + fn_all) if (tp_all + fn_all) > 0 else 0.0
    rec_small = tp_small / total_small_gt if total_small_gt > 0 else 0.0

    return {
        "images_evaluated": len(image_paths),
        "precision_all": round(prec_all, 4),
        "recall_all": round(rec_all, 4),
        "small_objects_gt_count": total_small_gt,
        "small_objects_tp": tp_small,
        "small_objects_recall": round(rec_small, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Дообучение YOLO на фото-датасетах БПЛА (ТЗ 0.1)")
    parser.add_argument("--data", type=Path, default=Path("config/uav_dataset.yaml"), help="Путь к dataset YAML")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Базовые веса (yolov8n.pt / yolov8s.pt / yolo11n.pt)")
    parser.add_argument("--imgsz", type=int, choices=[640, 1280], default=640, help="Входное разрешение (640 или 1280)")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--project", type=Path, default=Path("runs/uav_train"))
    parser.add_argument("--name", type=str, default="exp_uav")
    parser.add_argument("--val-images", type=Path, default=None, help="Папка val-изображений для расчёта small-objects Recall")
    parser.add_argument("--val-labels", type=Path, default=None, help="Папка val-разметки (.txt)")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Пакет 'ultralytics' не установлен. Установите его на GPU-машине: pip install ultralytics"
        ) from exc

    model = YOLO(args.model)

    # - scale и hsv_* моделируют дальность, контраст и освещённость
    train_results = model.train(
        data=str(args.data),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        project=str(args.project),
        name=args.name,
        exist_ok=True,

        scale=0.5,
        translate=0.1,
        degrees=5.0,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.0,
 
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.45,
        mosaic=0.8,
        close_mosaic=15,
        plots=True,  # true - авто-сохранение confusion_matrix.png и PR-кривых
    )

    best_pt = Path(train_results.save_dir) / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))
    val_metrics = best_model.val(data=str(args.data), imgsz=args.imgsz, device=args.device, plots=True)

    report = {
        "weights_path": str(best_pt),
        "imgsz": args.imgsz,
        "mAP50": round(float(val_metrics.box.map50), 4),
        "mAP50_95": round(float(val_metrics.box.map), 4),
        "precision": round(float(val_metrics.box.mp), 4),
        "recall": round(float(val_metrics.box.mr), 4),
    }

    if args.val_images and args.val_labels:
        report["small_objects"] = evaluate_small_objects(
            model=best_model,
            images_dir=args.val_images,
            labels_dir=args.val_labels,
            imgsz=args.imgsz,
        )

    report_path = Path(train_results.save_dir) / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Отчёт сохранён: {report_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()