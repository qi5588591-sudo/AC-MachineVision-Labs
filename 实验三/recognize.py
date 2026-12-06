"""Train a CNN on MNIST and recognize a row of handwritten digits."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "模型" / "mnist_cnn.pt"
RESULTS = ROOT / "结果"
DATA = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "MachineVisionData"
MEAN, STD = 0.1307, 0.3081


class DigitCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
            nn.Dropout(0.15), nn.Linear(64, 10),
        )


def train(epochs):
    torch.manual_seed(42)
    normalize = [transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))]
    training = datasets.MNIST(
        DATA, train=True, download=True,
        transform=transforms.Compose([
            transforms.RandomAffine(12, translate=(0.08, 0.08),
                                    scale=(0.85, 1.15), shear=8),
            *normalize,
        ]),
    )
    test = datasets.MNIST(DATA, train=False, download=True,
                          transform=transforms.Compose(normalize))
    train_loader = DataLoader(training, batch_size=128, shuffle=True)
    test_loader = DataLoader(test, batch_size=256)
    model = DigitCNN().to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_total = 0.0
        correct = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            logits = model(x.contiguous(memory_format=torch.channels_last))
            loss = loss_function(logits, y)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(y)
            correct += (logits.detach().argmax(1) == y).sum().item()
        row = {"epoch": epoch, "loss": loss_total / len(training),
               "train_accuracy": correct / len(training)}
        history.append(row)
        print(row, flush=True)

    model.eval()
    confusion = torch.zeros((10, 10), dtype=torch.int64)
    with torch.inference_mode():
        for x, y in test_loader:
            predictions = model(x.contiguous(memory_format=torch.channels_last)).argmax(1)
            confusion += torch.bincount(10 * y + predictions, minlength=100).reshape(10, 10)
    metrics = {"train_count": len(training), "test_count": len(test),
               "test_accuracy": confusion.trace().item() / len(test),
               "confusion_matrix": confusion.tolist(), "epochs": history,
               "batch_size": 128, "learning_rate": 0.001, "seed": 42}
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS)
    (RESULTS / "MNIST测试.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"MNIST test accuracy: {metrics['test_accuracy']:.2%}", flush=True)


def segment_digits(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Subtract the local paper shade. Pen strokes produce positive responses.
    sigma = max(gray.shape) / 135
    shade = cv2.GaussianBlur(gray, (0, 0), sigma)
    contrast = cv2.subtract(shade, gray)
    threshold, _ = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    binary = (contrast >= max(12, threshold)).astype(np.uint8) * 255
    rows, cols = binary.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    frame = np.zeros_like(binary)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if (area >= 24 and 3 <= h <= 0.32 * rows and w <= 0.22 * cols
                and x > 0 and y > 0 and x + w < cols and y + h < rows):
            patch = frame[y:y+h, x:x+w]
            patch[labels[y:y+h, x:x+w] == i] = 255

    # Use the row with the strongest ink projection to reject distant marks.
    row_sum = (frame > 0).sum(axis=1).astype(np.float32)
    smoothed = cv2.GaussianBlur(row_sum[:, None], (1, 0), 0, sigmaY=0.012 * rows)
    center = int(np.argmax(smoothed))
    top, bottom = max(0, center - int(0.14 * rows)), min(rows, center + int(0.14 * rows))
    frame[:top] = 0
    frame[bottom:] = 0
    occupied = (frame > 0).sum(axis=0) >= 2
    edges = np.flatnonzero(np.diff(np.r_[False, occupied, False].astype(np.int8)))
    groups = []
    for left, right in edges.reshape(-1, 2):
        if groups and left - groups[-1][1] <= max(2, cols // 600):
            groups[-1][1] = right
        else:
            groups.append([left, right])

    boxes = []
    for left, right in groups:
        ys, xs = np.where(frame[:, left:right] > 0)
        if ys.size >= 50 and np.ptp(ys) >= 0.018 * rows:
            boxes.append((int(left + xs.min()), int(ys.min()),
                          int(left + xs.max() + 1), int(ys.max() + 1)))
    return frame, boxes


def mnist_patch(binary):
    height, width = binary.shape
    scale = 21 / max(height, width)
    resized = cv2.resize(binary, (max(1, round(width * scale)), max(1, round(height * scale))),
                         interpolation=cv2.INTER_AREA)
    patch = np.zeros((28, 28), dtype=np.uint8)
    y, x = (28 - resized.shape[0]) // 2, (28 - resized.shape[1]) // 2
    patch[y:y+resized.shape[0], x:x+resized.shape[1]] = resized
    moments = cv2.moments(patch)
    dx = np.clip(13.5 - moments["m10"] / moments["m00"], -2.5, 2.5)
    dy = np.clip(13.5 - moments["m01"] / moments["m00"], -2.5, 2.5)
    return cv2.warpAffine(patch, np.float32([[1, 0, dx], [0, 1, dy]]), (28, 28))


def classify(model, patches):
    # An average over small tilts reduces sensitivity to pen slant.
    variants = [patches]
    for angle in (-15, 15):
        rotation = cv2.getRotationMatrix2D((13.5, 13.5), angle, 1)
        variants.append(np.stack([cv2.warpAffine(p, rotation, (28, 28)) for p in patches]))
    batch = np.concatenate(variants)
    tensor = (torch.from_numpy(batch[:, None]).float() / 255 - MEAN) / STD
    with torch.inference_mode():
        predictions = model(tensor).softmax(1).numpy().reshape(len(variants), len(patches), 10)
    cnn = predictions.mean(axis=0)
    scores = cnn.copy()
    # An enclosed lower loop favors an open-top 8 when the CNN favors 3.
    # Restrict this shape cue to the 3/8 ambiguity to retain 0, 6 and 9.
    for patch, votes, adjusted in zip(patches, cnn, scores):
        if votes.argmax() != 3 or votes[8] < votes[3] / 4:
            continue
        background = (patch < 80).astype(np.uint8)
        _, _, stats, centers = cv2.connectedComponentsWithStats(background)
        for (x, y, width, height, area), (_, cy) in zip(stats[1:], centers[1:]):
            if x > 0 and y > 0 and x + width < 28 and y + height < 28 and area >= 8 and cy >= 14:
                adjusted[8] *= 4
                break
    return predictions[0], cnn, scores.argmax(axis=1)


def recognize(path, model):
    with Image.open(path) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    # Resize uniformly to make connected component thresholds scale-stable.
    scale = min(1, 1600 / max(rgb.shape[:2]))
    working = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    frame, boxes = segment_digits(working)
    if not boxes:
        raise ValueError(f"No handwritten digits segmented in {path.name}")
    patches = np.stack([mnist_patch(frame[y1:y2, x1:x2]) for x1, y1, x2, y2 in boxes])
    single_view, probabilities, digits = classify(model, patches)
    output = RESULTS / path.stem
    output.mkdir(parents=True, exist_ok=True)
    preview = working.copy()
    records = []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        label = int(digits[i])
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 230, 135), 3)
        cv2.putText(preview, str(label), (x1, y1 - 9), cv2.FONT_HERSHEY_SIMPLEX,
                    0.85, (0, 230, 135), 2, cv2.LINE_AA)
        records.append({
            "digit": label,
            "cnn_digit": int(probabilities[i].argmax()),
            "cnn_probability_for_selected_digit": float(probabilities[i, label]),
            "shape_cue_changed_label": bool(label != probabilities[i].argmax()),
            "xyxy_original": [round(value / scale) for value in (x1, y1, x2, y2)],
        })
    sequence = "".join(str(digit) for digit in digits)
    payload = {
        "image": path.name,
        "student_id": sequence,
        "single_view_cnn": "".join(str(digit) for digit in single_view.argmax(axis=1)),
        "multi_view_cnn": "".join(str(digit) for digit in probabilities.argmax(axis=1)),
        "digits": records,
    }
    (output / "识别结果.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (output / "学号.txt").write_text(sequence + "\n", encoding="utf-8")
    Image.fromarray(frame).save(output / "二值图.png")
    Image.fromarray(preview).save(output / "分割与识别.jpg", quality=92)
    strip = np.concatenate([np.pad(patch, 2, constant_values=32) for patch in patches], axis=1)
    Image.fromarray(strip).resize((strip.shape[1] * 4, 128), Image.Resampling.NEAREST).save(
        output / "CNN输入.png"
    )
    print(f"{path.name}: {sequence}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--images", type=Path, default=ROOT / "图片")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(4)
    if args.train or args.train_only:
        train(args.epochs)
    if args.train_only:
        return
    model = DigitCNN()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    model.eval()
    inputs = [args.images] if args.images.is_file() else sorted(args.images.glob("*.jpg"))
    if not inputs:
        parser.error(f"No JPG inputs in {args.images}")
    for path in inputs:
        recognize(path, model)


if __name__ == "__main__":
    main()
