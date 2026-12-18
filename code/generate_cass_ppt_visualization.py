#!/usr/bin/env python3
"""Generate a presentation-friendly visualization of real CASS weights.

This script reuses the original ConfidenceAwareSparseSupervision module. It
changes only the display mapping (percentile stretch and gamma correction),
never the confidence values used for training.
"""

import argparse
import math
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from confidence_module import ConfidenceAwareSparseSupervision
from project_paths import PPT_ASSETS, TRAIN_DATA


INPUT_SIZE = 518
PANEL_SIZE = 820


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default=str(TRAIN_DATA),
    )
    parser.add_argument(
        "--split-file",
        help="Defaults to splits/val.txt under --data-root",
    )
    parser.add_argument("--stem", default=None)
    parser.add_argument(
        "--output",
        default=str(PPT_ASSETS / "cass_confidence_overlay_ppt.png"),
    )
    parser.add_argument("--gamma", type=float, default=0.45)
    parser.add_argument("--percentile-low", type=float, default=5.0)
    parser.add_argument("--percentile-high", type=float, default=95.0)
    return parser.parse_args()


def load_stems(split_file):
    with open(split_file, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def load_sample(data_root, stem):
    rgb_path = os.path.join(data_root, "rgb", stem + ".png")
    depth_path = os.path.join(data_root, "depth", stem + ".png")
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    depth_u16 = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if rgb is None or depth_u16 is None:
        raise FileNotFoundError(f"Missing RGB/depth pair for {stem}")

    rgb = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    depth = depth_u16.astype(np.float32) / 100.0
    depth = cv2.resize(depth, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_NEAREST)
    mask = depth > 0
    return rgb, depth, mask


def compute_confidence(depth, mask, cass):
    depth_t = torch.from_numpy(depth).unsqueeze(0).float()
    mask_t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        confidence = cass(depth_t, mask_t).squeeze(0).cpu().numpy()
    return confidence


def select_stem(data_root, stems, cass):
    """Pick a validation frame with enough points and visible weight contrast."""
    best = None
    for stem in stems:
        try:
            _, depth, mask = load_sample(data_root, stem)
        except FileNotFoundError:
            continue
        valid_count = int(mask.sum())
        if valid_count < 100:
            continue
        confidence = compute_confidence(depth, mask, cass)
        values = confidence[mask]
        q10, q90 = np.percentile(values, [10, 90])
        contrast = float(q90 - q10)
        score = contrast * math.log1p(valid_count)
        if best is None or score > best[0]:
            best = (score, stem, valid_count, contrast)
    if best is None:
        raise RuntimeError("No valid RGB/depth pair found in the split")
    print(
        f"Selected {best[1]}: valid={best[2]}, "
        f"q90-q10={best[3]:.4f}"
    )
    return best[1]


def display_normalize(values, mask, low_pct, high_pct, gamma):
    valid_values = values[mask]
    low, high = np.percentile(valid_values, [low_pct, high_pct])
    if high <= low:
        low = float(valid_values.min())
        high = float(valid_values.max())
    normalized = np.clip((values - low) / (high - low + 1e-8), 0.0, 1.0)
    normalized = np.power(normalized, gamma)
    return normalized, float(low), float(high)


def colorize_scalar(values, colormap):
    u8 = np.clip(values * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(u8, colormap)


def overlay_points(rgb, point_color, mask, point_size=5, alpha=0.92):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (point_size, point_size))
    visible_mask = cv2.dilate(mask.astype(np.uint8) * 255, kernel) > 0
    visible_color = cv2.dilate(point_color, kernel)

    base = cv2.addWeighted(rgb, 0.72, np.full_like(rgb, 255), 0.28, 0)
    output = base.copy()
    blended = cv2.addWeighted(base, 1.0 - alpha, visible_color, alpha, 0)
    output[visible_mask] = blended[visible_mask]
    return output


def put_centered_text(canvas, text, center_x, baseline_y, scale, color, thickness=2):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, _), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.putText(
        canvas,
        text,
        (int(center_x - width / 2), baseline_y),
        font,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_arrow(canvas, x1, y, x2):
    color = (142, 84, 37)  # dark blue in BGR
    cv2.arrowedLine(canvas, (x1, y), (x2, y), color, 8, cv2.LINE_AA, tipLength=0.18)


def draw_colorbar(canvas, x, y, width, height):
    gradient = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    gradient = np.repeat(gradient, height, axis=0)
    bar = colorize_scalar(gradient, cv2.COLORMAP_VIRIDIS)
    canvas[y : y + height, x : x + width] = bar
    cv2.rectangle(canvas, (x, y), (x + width, y + height), (90, 90, 90), 1)
    cv2.putText(
        canvas, "Low", (x - 58, y + height - 2), cv2.FONT_HERSHEY_SIMPLEX,
        0.58, (45, 45, 45), 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, "High", (x + width + 12, y + height - 2), cv2.FONT_HERSHEY_SIMPLEX,
        0.58, (45, 45, 45), 1, cv2.LINE_AA,
    )


def compose_figure(rgb, depth, mask, confidence, args, stem):
    depth_display = np.clip(depth / 120.0, 0.0, 1.0)
    depth_color = colorize_scalar(depth_display, cv2.COLORMAP_TURBO)
    sparse_panel = overlay_points(rgb, depth_color, mask, point_size=5, alpha=0.94)

    confidence_display, low, high = display_normalize(
        confidence,
        mask,
        args.percentile_low,
        args.percentile_high,
        args.gamma,
    )
    confidence_color = colorize_scalar(confidence_display, cv2.COLORMAP_VIRIDIS)
    confidence_panel = overlay_points(
        rgb, confidence_color, mask, point_size=6, alpha=0.96
    )

    sparse_panel = cv2.resize(
        sparse_panel, (PANEL_SIZE, PANEL_SIZE), interpolation=cv2.INTER_CUBIC
    )
    confidence_panel = cv2.resize(
        confidence_panel, (PANEL_SIZE, PANEL_SIZE), interpolation=cv2.INTER_CUBIC
    )

    margin = 55
    gap = 185
    top = 105
    bottom = 145
    canvas_h = top + PANEL_SIZE + bottom
    canvas_w = margin * 2 + PANEL_SIZE * 2 + gap
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    left_x = margin
    right_x = margin + PANEL_SIZE + gap
    canvas[top : top + PANEL_SIZE, left_x : left_x + PANEL_SIZE] = sparse_panel
    canvas[top : top + PANEL_SIZE, right_x : right_x + PANEL_SIZE] = confidence_panel

    border = (150, 150, 150)
    cv2.rectangle(
        canvas, (left_x, top), (left_x + PANEL_SIZE, top + PANEL_SIZE), border, 2
    )
    cv2.rectangle(
        canvas, (right_x, top), (right_x + PANEL_SIZE, top + PANEL_SIZE), border, 2
    )

    title_color = (125, 64, 26)
    put_centered_text(
        canvas, "Sparse LiDAR Supervision", left_x + PANEL_SIZE // 2, 72,
        0.95, title_color, 2,
    )
    put_centered_text(
        canvas, "CASS Confidence Overlay", right_x + PANEL_SIZE // 2, 72,
        0.95, title_color, 2,
    )

    arrow_y = top + PANEL_SIZE // 2
    draw_arrow(canvas, left_x + PANEL_SIZE + 30, arrow_y, right_x - 30)
    put_centered_text(
        canvas, "same LiDAR points", left_x + PANEL_SIZE + gap // 2,
        arrow_y - 32, 0.53, (70, 70, 70), 1,
    )

    bar_width = 430
    bar_height = 24
    bar_x = right_x + (PANEL_SIZE - bar_width) // 2
    bar_y = top + PANEL_SIZE + 30
    draw_colorbar(canvas, bar_x, bar_y, bar_width, bar_height)

    note = (
        f"Display normalization: P{args.percentile_low:g}-P{args.percentile_high:g}, "
        f"gamma={args.gamma:g} | training weights unchanged"
    )
    put_centered_text(
        canvas, note, right_x + PANEL_SIZE // 2, bar_y + 72,
        0.47, (75, 75, 75), 1,
    )
    put_centered_text(
        canvas, f"OSDaR23 sample: {stem}", left_x + PANEL_SIZE // 2,
        bar_y + 72, 0.47, (75, 75, 75), 1,
    )
    return canvas, low, high


def main():
    args = parse_args()
    cass = ConfidenceAwareSparseSupervision()
    split_file = args.split_file or Path(args.data_root) / "splits" / "val.txt"
    stems = load_stems(split_file)
    stem = args.stem or select_stem(args.data_root, stems, cass)

    rgb, depth, mask = load_sample(args.data_root, stem)
    confidence = compute_confidence(depth, mask, cass)
    figure, low, high = compose_figure(rgb, depth, mask, confidence, args, stem)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), figure):
        raise RuntimeError(f"Failed to write {output}")

    values = confidence[mask]
    print(f"Saved: {output}")
    print(f"Size: {figure.shape[1]}x{figure.shape[0]}")
    print(
        "Raw CASS weights: "
        f"min={values.min():.6f}, median={np.median(values):.6f}, "
        f"max={values.max():.6f}"
    )
    print(f"Display stretch: low={low:.6f}, high={high:.6f}")


if __name__ == "__main__":
    main()
