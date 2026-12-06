"""Locate blue shared bicycles using a COCO-pretrained YOLO11s detector."""

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "MachineVisionData"
WEIGHT_NAME = "yolo11s.pt"
WEIGHT_URL = "https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11s.pt"
WEIGHT_SHA256 = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
BICYCLE = 1  # Zero-based COCO index
IMAGE_SIZE = 960
CONFIDENCE = 0.20
BLUE_FRACTION = 0.014
TILE_SCALE = 0.62


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[int, int, int, int]
    confidence: float
    blue_fraction: float
    source: str


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_weights():
    DATA.mkdir(parents=True, exist_ok=True)
    weights = DATA / WEIGHT_NAME
    if weights.exists():
        if digest(weights) != WEIGHT_SHA256:
            raise ValueError(f"SHA-256 mismatch for {weights}")
        return weights
    with NamedTemporaryFile(dir=DATA, suffix=".part", delete=False) as download:
        temporary = Path(download.name)
    try:
        with urlopen(WEIGHT_URL, timeout=90) as response, temporary.open("wb") as stream:
            while data := response.read(1024 * 1024):
                stream.write(data)
        if digest(temporary) != WEIGHT_SHA256:
            raise ValueError("Downloaded YOLO11s weights do not match the reference SHA-256")
        temporary.replace(weights)
    finally:
        temporary.unlink(missing_ok=True)
    return weights


def predict(model, bgr, blue, bounds, source):
    left, top, right, bottom = bounds
    crop = np.ascontiguousarray(bgr[top:bottom, left:right])
    boxes = model.predict(crop, classes=[BICYCLE], conf=CONFIDENCE,
                          iou=0.68, imgsz=IMAGE_SIZE, device="cpu", verbose=False)[0].boxes
    image_h, image_w = bgr.shape[:2]
    records = []
    for (x1, y1, x2, y2), score in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().tolist()):
        # Boxes that hit an internal crop edge may represent only half a bike.
        if ((left > 0 and x1 <= 4) or (top > 0 and y1 <= 4)
                or (right < image_w and x2 >= right - left - 4)
                or (bottom < image_h and y2 >= bottom - top - 4)):
            continue
        box = (max(0, int(np.floor(x1)) + left), max(0, int(np.floor(y1)) + top),
               min(image_w, int(np.ceil(x2)) + left), min(image_h, int(np.ceil(y2)) + top))
        x1, y1, x2, y2 = box
        if x2 > x1 and y2 > y1:
            fraction = float(blue[y1:y2, x1:x2].mean())
            records.append(Detection(box, score, fraction, source))
    return records


def duplicates(first, second, blue_integral):
    ax1, ay1, ax2, ay2 = first.xyxy
    bx1, by1, bx2, by2 = second.xyxy
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    if x2 <= x1 or y2 <= y1:
        return False
    intersection = (x2 - x1) * (y2 - y1)
    iou = intersection / (area_a + area_b - intersection)
    containment = intersection / min(area_a, area_b)
    blue_overlap = int(blue_integral[y2, x2] - blue_integral[y1, x2]
                       - blue_integral[y2, x1] + blue_integral[y1, x1])
    smaller_blue = min(area_a * first.blue_fraction, area_b * second.blue_fraction)
    center_dx = abs(ax1 + ax2 - bx1 - bx2) / 2
    center_dy = abs(ay1 + ay2 - by1 - by2) / 2
    close = (center_dx <= 0.45 * min(ax2 - ax1, bx2 - bx1)
             and center_dy <= 0.36 * min(ay2 - ay1, by2 - by1))
    sparse = max(first.blue_fraction, second.blue_fraction) < 0.10
    same_paint = containment >= 0.55 and blue_overlap / smaller_blue >= 0.84
    return iou >= 0.55 or (same_paint and (close or sparse))


def fuse(records, blue_integral):
    kept = []
    for box in sorted(records, key=lambda record: record.confidence, reverse=True):
        if all(not duplicates(box, previous, blue_integral) for previous in kept):
            kept.append(box)
    return kept


def draw(bgr, detections):
    height, width = bgr.shape[:2]
    scale = min(1, 1600 / max(height, width))
    preview = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for record in detections:
        x1, y1, x2, y2 = (round(coordinate * scale) for coordinate in record.xyxy)
        color = (89, 231, 77)
        cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
        caption = f"{record.confidence:.2f}"
        cv2.putText(preview, caption, (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(preview, caption, (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, color, 1, cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))


def process(path, output, model):
    with Image.open(path) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    height, width = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (84, 73, 65), (120, 255, 255)) > 0
    full = predict(model, bgr, blue, (0, 0, width, height), "full")
    tile_w, tile_h = round(width * TILE_SCALE), round(height * TILE_SCALE)
    tiled = []
    for top in (0, height - tile_h):
        for left in (0, width - tile_w):
            tiled.extend(predict(model, bgr, blue, (left, top, left + tile_w, top + tile_h),
                                 f"tile_{left}_{top}"))

    blue_integral = cv2.integral(blue.astype(np.uint8), sdepth=cv2.CV_32S)
    baseline = fuse([proposal for proposal in full if proposal.blue_fraction >= BLUE_FRACTION],
                    blue_integral)
    candidates = [proposal for proposal in [*full, *tiled] if proposal.blue_fraction >= BLUE_FRACTION]
    detections = fuse(candidates, blue_integral)
    destination = output / path.stem
    destination.mkdir(parents=True, exist_ok=True)
    draw(bgr, baseline).save(destination / "整图基线.jpg", quality=91)
    draw(bgr, detections).save(destination / "共享单车.jpg", quality=91)
    records = [
        {"xyxy_original": list(detection.xyxy),
         "confidence": round(detection.confidence, 5),
         "blue_fraction": round(detection.blue_fraction, 5), "source": detection.source}
        for detection in detections
    ]
    payload = {"image": path.name, "original_size": [width, height],
               "model": WEIGHT_NAME, "training_data": "COCO", "coco_class": "bicycle",
               "confidence_threshold": CONFIDENCE, "blue_threshold": BLUE_FRACTION,
               "full_bicycle_candidates": len(full), "full_blue_bicycle_count": len(baseline),
               "tile_bicycle_candidates": len(tiled), "final_count": len(detections),
               "detections": records}
    (destination / "检测结果.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{path.name}: {len(full)} COCO full / {len(baseline)} blue full / "
          f"{len(detections)} fused", flush=True)
    return {key: value for key, value in payload.items() if key != "detections"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "图片")
    parser.add_argument("--output", type=Path, default=ROOT / "结果")
    args = parser.parse_args()
    images = [args.images] if args.images.is_file() else sorted(args.images.glob("*.jpg"))
    if not images:
        parser.error(f"No JPG inputs in {args.images}")
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model = YOLO(model_weights())
    summary = [process(path, args.output, model) for path in images]
    (args.output / "统计.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
