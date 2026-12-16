import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DEFAULT_CNN = FIGURES_DIR / "gradcam" / "gradcam_shared_a.png"
DEFAULT_VIT = RESULTS_DIR / "vit" / "figures" / "attention" / "rollout_shared_a.png"
DEFAULT_IMAGES = RESULTS_DIR / "gradcam_images.json"
DEFAULT_OUT = FIGURES_DIR / "rq4_combined.png"
DEFAULT_IDS = [6400, 2814, 156, 755, 6465, 5903]
CNN_NAMES = ["ResNet-50", "ConvNeXt-Tiny", "SmallCNN"]
VIT_NAMES = ["DeiT-S/16", "SmallViT"]
INK = (34, 34, 34)
NAVY = (31, 56, 100)


def find_runs(mask, min_len=50):
    runs, start = [], None
    for i, value in enumerate(list(mask) + [False]):
        if value and start is None:
            start = i
        if not value and start is not None:
            if i - start > min_len:
                runs.append((start, i))
            start = None
    return runs


def tile_grid(image):
    pixels = np.asarray(image.convert("RGB")).astype(int)
    background = pixels[0, 0]
    content = np.abs(pixels - background).sum(axis=2) > 60
    rows = find_runs(content[:, 10:170].mean(axis=1) > 0.5)
    cols = find_runs(content[rows[0][0] + 50])
    return rows, cols


def load_font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def crop_cell(image, row, col, label_height):
    return image.crop((col[0] - 10, row[0] - label_height, col[1] + 10, row[1]))


def main():
    parser = argparse.ArgumentParser(description="Combine CNN Grad-CAM and ViT rollout panels into one RQ4 figure")
    parser.add_argument("--cnn", type=Path, default=DEFAULT_CNN)
    parser.add_argument("--vit", type=Path, default=DEFAULT_VIT)
    parser.add_argument("--image-list", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--ids", type=int, nargs="+", default=DEFAULT_IDS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    panel_ids = json.loads(args.image_list.read_text())["indices"][:10]
    missing = [i for i in args.ids if i not in panel_ids]
    if missing:
        raise SystemExit(f"ids not in panel (a): {missing}")
    positions = [panel_ids.index(i) for i in args.ids]

    cnn_image, vit_image = Image.open(args.cnn).convert("RGB"), Image.open(args.vit).convert("RGB")
    cnn_rows, cnn_cols = tile_grid(cnn_image)
    vit_rows, vit_cols = tile_grid(vit_image)
    if len(cnn_rows) != len(vit_rows) or len(cnn_cols) != 4 or len(vit_cols) != 3:
        raise SystemExit(f"unexpected layout: cnn {len(cnn_rows)}x{len(cnn_cols)}, vit {len(vit_rows)}x{len(vit_cols)}")

    label_height = 30
    sources = [(cnn_image, cnn_rows, cnn_cols[c]) for c in range(4)] + [(vit_image, vit_rows, vit_cols[c]) for c in (1, 2)]
    cell_w = max(col[1] - col[0] for _, _, col in sources) + 20
    cell_h = max(r[1] - r[0] for r in cnn_rows) + label_height
    group_gap, row_gap, header_h, group_h = 30, 12, 40, 40
    width = cell_w * 6 + group_gap
    height = group_h + header_h + len(positions) * (cell_h + row_gap)

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font_group, font_header = load_font(24, bold=True), load_font(22, bold=True)
    x_of = [c * cell_w + (group_gap if c >= 4 else 0) for c in range(6)]

    draw.text((x_of[1] + 1.5 * cell_w, group_h // 2), "CNN: Grad-CAM (predicted class)", font=font_group, fill=NAVY, anchor="mm")
    draw.text((x_of[4] + cell_w, group_h // 2), "ViT: attention rollout", font=font_group, fill=NAVY, anchor="mm")
    for c, name in enumerate(["image"] + CNN_NAMES + VIT_NAMES):
        draw.text((x_of[c] + cell_w // 2, group_h + header_h // 2), name, font=font_header, fill=INK, anchor="mm")

    for r, position in enumerate(positions):
        y = group_h + header_h + r * (cell_h + row_gap)
        for c, (source, rows, col) in enumerate(sources):
            canvas.paste(crop_cell(source, rows[position], col, label_height), (x_of[c], y))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(f"saved {args.out} ({canvas.width}x{canvas.height}), images {args.ids}")


if __name__ == "__main__":
    main()