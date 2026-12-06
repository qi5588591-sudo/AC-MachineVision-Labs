"""Detect campus-road paint with color masks and probabilistic Hough voting."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
COLORS = {"left_white": (0, 220, 255), "right_white": (0, 220, 255),
          "center_yellow": (255, 185, 0)}


@dataclass
class Segment:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def slope(self):
        return (self.x2 - self.x1) / (self.y2 - self.y1)

    @property
    def height(self):
        return self.y2 - self.y1

    def x_at(self, y):
        return self.x1 + self.slope * (y - self.y1)


def candidate_masks(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    roi = np.zeros_like(gray)
    cv2.fillPoly(roi, [np.int32([
        (0, height - 1), (0, round(height * 0.62)),
        (round(width * 0.16), round(height * 0.385)),
        (round(width * 0.86), round(height * 0.385)),
        (width - 1, round(height * 0.59)), (width - 1, height - 1),
    ])], 255)
    yellow = cv2.inRange(hsv, (12, 62, 82), (42, 255, 255))
    bright = cv2.inRange(hsv, (0, 0, 106), (179, 119, 255))
    top_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((7, 49), np.uint8))
    white = bright & ((top_hat >= 12).astype(np.uint8) * 255) & cv2.bitwise_not(yellow)
    edge_map = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 105)
    dilation = np.ones((5, 5), np.uint8)
    white_edges = edge_map & cv2.dilate(white, dilation) & roi
    yellow_edges = edge_map & cv2.dilate(yellow, dilation) & roi
    return white_edges, yellow_edges


def hough_candidates(edges, yellow):
    height, width = edges.shape
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=15 if yellow else 30,
                           minLineLength=14 if yellow else 32,
                           maxLineGap=8 if yellow else 19)
    groups = {"center_yellow": []} if yellow else {"left_white": [], "right_white": []}
    if lines is None:
        return groups
    for x1, y1, x2, y2 in lines[:, 0].tolist():
        if y1 > y2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if y2 - y1 < 7 or abs(x2 - x1) > 3.8 * (y2 - y1):
            continue
        segment = Segment(x1, y1, x2, y2)
        road_x = segment.x_at(0.70 * height)
        if yellow and 0.13 * width < road_x < 0.71 * width:
            if -2.0 <= segment.slope <= 0.70:
                groups["center_yellow"].append(segment)
        if not yellow and segment.height >= 16:
            vanishing_x = segment.x_at(0.47 * height)
            if not 0.08 * width <= vanishing_x <= 0.94 * width:
                continue
            if segment.slope < -0.35 and road_x < 0.19 * width:
                groups["left_white"].append(segment)
            if segment.slope > 0.35 and road_x > 0.69 * width:
                groups["right_white"].append(segment)
    return groups


def merge_intervals(segments, gap):
    merged = []
    for start, end in sorted((s.y1, s.y2) for s in segments):
        if merged and start <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def detect_track(segments, label, width):
    if not segments:
        return []
    # Each Hough segment proposes a track. Compare orientation and distance
    # at the measured midpoint so short distant dashes can join longer ones.
    yellow = label == "center_yellow"
    tracks = []
    for seed in segments:
        group = []
        for candidate in segments:
            y = (candidate.y1 + candidate.y2) / 2
            angle = abs(np.arctan(seed.slope) - np.arctan(candidate.slope))
            if angle <= (0.25 if yellow else 0.13):
                dx = abs(seed.x_at(y) - candidate.x_at(y))
                if dx <= width * (0.018 if yellow else 0.021):
                    group.append(candidate)
        intervals = merge_intervals(group, gap=0)
        support = sum(end - start for start, end in intervals)
        extent = intervals[-1][1] - intervals[0][0]
        # Favor paint supported over several rows. A long extrapolation
        # between measured points contributes very little to selection.
        tracks.append((support + 0.12 * extent, group))
    _, best = max(tracks, key=lambda item: item[0])
    ys = np.array([y for s in best for y in (s.y1, s.y2)], dtype=float)
    xs = np.array([x for s in best for x in (s.x1, s.x2)], dtype=float)
    slope, intercept = np.polyfit(ys, xs, 1)
    intervals = merge_intervals(best, gap=9 if yellow else 28)
    return [
        ((int(np.clip(round(slope * y1 + intercept), 0, width - 1)), y1),
         (int(np.clip(round(slope * y2 + intercept), 0, width - 1)), y2))
        for y1, y2 in intervals if y2 - y1 >= 10
    ]


def road_start(tracks, height):
    left, right = (tracks[name] for name in ("left_white", "right_white"))
    if not left or not right:
        return round(0.385 * height)
    left_line = Segment(*left[0][0], *left[-1][1])
    right_line = Segment(*right[0][0], *right[-1][1])
    slope_difference = right_line.slope - left_line.slope
    if slope_difference <= 0:
        return round(0.385 * height)
    intersection_y = (left_line.x_at(0) - right_line.x_at(0)) / slope_difference
    return round(np.clip(intersection_y + 0.008 * height, 0.385 * height, 0.55 * height))


def process(path, destination):
    with Image.open(path) as image:
        im = ImageOps.exif_transpose(image).convert("RGB")
        size = im.size
        im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        working = np.array(im)
    height, width = working.shape[:2]
    white, yellow = candidate_masks(working)
    candidates = {**hough_candidates(white, yellow=False),
                  **hough_candidates(yellow, yellow=True)}
    tracks = {label: detect_track(segments, label, width) for label, segments in candidates.items()}
    first_road_row = road_start(tracks, height)
    overlay = working.copy()
    records = []
    for label, segments in tracks.items():
        for a, b in segments:
            if b[1] - first_road_row < 8:
                continue
            if a[1] < first_road_row:
                line = Segment(*a, *b)
                a = (round(line.x_at(first_road_row)), first_road_row)
            cv2.line(overlay, a, b, COLORS[label], 5, cv2.LINE_AA)
            records.append({
                "type": label,
                "endpoints_original_xy": [
                    [round(x * size[0] / width), round(y * size[1] / height)]
                    for x, y in (a, b)
                ],
            })
    result = destination / path.stem
    result.mkdir(parents=True, exist_ok=True)
    Image.fromarray(white | yellow).save(result / "候选边缘.png")
    Image.fromarray(overlay).save(result / "车道线.jpg", quality=92)
    payload = {"image": path.name, "original_size": list(size),
               "working_size": [width, height],
               "first_road_row_working": first_road_row,
               "hough_candidates": {name: len(found) for name, found in candidates.items()},
               "segments": records}
    (result / "车道线.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{path.name}: {len(records)} segments {payload['hough_candidates']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "图片")
    parser.add_argument("--output", type=Path, default=ROOT / "结果")
    args = parser.parse_args()
    images = [args.images] if args.images.is_file() else sorted(args.images.glob("*.jpg"))
    if not images:
        parser.error(f"No JPG inputs in {args.images}")
    for path in images:
        process(path, args.output)


if __name__ == "__main__":
    main()
