"""Apply explicit 3x3 convolution, RGB histograms and LBP to campus photos."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
SOBEL_X = ((-1, 0, 1), (-2, 0, 2), (-1, 0, 1))
SOBEL_Y = ((-1, -2, -1), (0, 0, 0), (1, 2, 1))
GIVEN = ((1, 0, -1), (2, 0, -2), (1, 0, -1))
NEIGHBORS = ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))


def pad_replicated(gray):
    height, width = gray.shape
    padded = np.empty((height + 2, width + 2), dtype=gray.dtype)
    padded[1:-1, 1:-1] = gray
    padded[1:-1, 0] = gray[:, 0]
    padded[1:-1, -1] = gray[:, -1]
    padded[0] = padded[1]
    padded[-1] = padded[-2]
    return padded


def convolve(padded, height, width, kernel):
    response = np.zeros((height, width), dtype=np.int16)
    for row in range(3):
        for col in range(3):
            weight = kernel[2 - row][2 - col]
            if weight:
                response += weight * padded[row:row+height, col:col+width]
    return response


def count_levels(channel):
    # Increment bins explicitly. NumPy only supplies the pixel storage.
    counts = [0] * 256
    for pixel in channel.tobytes():
        counts[pixel] += 1
    return counts


def lbp_texture(gray, padded):
    height, width = gray.shape
    codes = np.zeros((height, width), dtype=np.uint8)
    for bit, (row, col) in enumerate(NEIGHBORS):
        neighbor = padded[row:row+height, col:col+width]
        codes |= (neighbor >= gray).astype(np.uint8) << bit
    counts = count_levels(codes)
    return np.array([count / gray.size for count in counts], dtype=np.float32)


def render_histogram(histograms, pixel_count, output):
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    for channel, color, counts in zip("RGB", ("#c63647", "#278654", "#2f62b3"), histograms):
        ax.plot(range(256), [count / pixel_count for count in counts],
                color=color, linewidth=1.15, label=channel)
    ax.set(xlim=(0, 255), xlabel="Intensity", ylabel="Pixel fraction")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def response_image(magnitude):
    # Use the same display transfer for both filters. Gamma makes weak edges
    # visible while leaving the raw magnitudes used for statistics unchanged.
    fraction = (magnitude / 1020).clip(0, 1)
    return (255 * fraction ** 0.55).astype(np.uint8)


def process(path, destination):
    with Image.open(path) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    height, width = rgb.shape[:2]
    output = destination / path.stem
    output.mkdir(parents=True, exist_ok=True)
    r, g, b = (rgb[:, :, i].astype(np.uint16) for i in range(3))
    gray = ((77 * r + 150 * g + 29 * b + 128) >> 8).astype(np.int16)
    padded = pad_replicated(gray)
    gx = convolve(padded, height, width, SOBEL_X)
    gy = convolve(padded, height, width, SOBEL_Y)
    given = convolve(padded, height, width, GIVEN)
    magnitude = (gx.astype(np.int32) ** 2 + gy.astype(np.int32) ** 2) ** 0.5
    sobel_view = response_image(magnitude)
    given_view = response_image(abs(given))
    Image.fromarray(sobel_view).save(output / "Sobel.jpg", quality=95)
    Image.fromarray(given_view).save(output / "给定卷积核.jpg", quality=95)

    histograms = [count_levels(rgb[:, :, i]) for i in range(3)]
    with (output / "RGB计数.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("intensity", "R", "G", "B"))
        writer.writerows((level, *counts) for level, counts in enumerate(zip(*histograms)))
    render_histogram(histograms, gray.size, output / "RGB直方图.png")
    texture = lbp_texture(gray, padded)
    np.save(output / "LBP纹理.npy", texture, allow_pickle=False)
    return {
        "image": path.name,
        "width": width,
        "height": height,
        "mean_sobel_magnitude": round(float(magnitude.mean()), 3),
        "mean_given_kernel_magnitude": round(float(abs(given).mean()), 3),
        "most_frequent_lbp_code": int(texture.argmax()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "图片")
    parser.add_argument("--output", type=Path, default=ROOT / "结果")
    args = parser.parse_args()
    images = [args.images] if args.images.is_file() else sorted(args.images.glob("*.jpg"))
    if not images:
        parser.error(f"No JPG inputs in {args.images}")
    records = []
    for path in images:
        record = process(path, args.output)
        records.append(record)
        print(record, flush=True)
    (args.output / "统计.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
