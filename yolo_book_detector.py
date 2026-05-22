import argparse
import os
import json
from pathlib import Path
from tqdm import tqdm

import cv2
import numpy as np
from ultralytics import YOLO


def detect_books(source_dir, output_dir, model_path, conf, device, save_crops):
    source = Path(source_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(model_path)
    # allow passing either a directory or a single image file
    if source.is_file():
        images = [source]
    elif source.is_dir():
        images = sorted([p for p in source.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')])
    else:
        print(f"No images found at {source}")
        return
    all_results = {}

    if not images:
        print(f"No images found in {source_dir}")
        return

    results = model.predict(source=[str(p) for p in images], conf=conf, device=device, imgsz=640)

    for res, img_path in tqdm(list(zip(results, images)), desc='Detecting'):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        img_results = []

        boxes = getattr(res, 'boxes', None)
        if boxes is None or len(boxes) == 0:
            all_results[img_path.name] = img_results
            continue

        # boxes.xyxy, boxes.conf, boxes.cls may be torch tensors
        try:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
        except Exception:
            # fallback if already numpy
            xyxy = np.array(boxes.xyxy)
            confs = np.array(boxes.conf)
            cls_ids = np.array(boxes.cls).astype(int)

        for (x1, y1, x2, y2), c, cid in zip(xyxy, confs, cls_ids):
            name = model.names.get(int(cid), str(cid)).lower()
            if name != 'book':
                continue

            x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(w - 1, x2)), int(min(h - 1, y2))
            entry = {'bbox': [x1, y1, x2, y2], 'conf': float(c), 'class_id': int(cid), 'class_name': 'book'}
            img_results.append(entry)

            # draw box on image
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"book {c:.2f}", (x1, max(10, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            if save_crops:
                crop = img[y1:y2, x1:x2]
                crop_path = output_dir / f"{img_path.stem}_book_{x1}_{y1}.jpg"
                cv2.imwrite(str(crop_path), crop)

        # save annotated image
        out_img_path = output_dir / img_path.name
        cv2.imwrite(str(out_img_path), img)
        all_results[img_path.name] = img_results

    # save results JSON
    json_path = output_dir / 'detection_results.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)

    print(f"Saved annotated images and results to {output_dir}")


def parse_args():
    p = argparse.ArgumentParser(description='Detect books in images using YOLO')
    p.add_argument('--source', default='images', help='Source images directory')
    p.add_argument('--output', default='results', help='Output directory')
    p.add_argument('--model', default='yolov8n.pt', help='YOLO model path or name')
    p.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    p.add_argument('--device', default='cpu', help='Device, e.g. cpu or 0 (GPU)')
    p.add_argument('--save-crops', action='store_true', help='Save cropped book images')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    detect_books(args.source, args.output, args.model, args.conf, args.device, args.save_crops)
