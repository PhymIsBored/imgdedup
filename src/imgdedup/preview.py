"""Terminal truecolor half-block image & aligned diff-heatmap renderer for the TUI."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from rich.text import Text

from imgdedup.io_utils import load_image_rgb
from imgdedup.verify_cpu import align_pair_ransac


def _fit_rgb(rgb: np.ndarray, max_cols: int, max_px_rows: int) -> np.ndarray:
    """Resize RGB array to fit inside (max_cols, max_px_rows) keeping aspect ratio."""
    h, w = rgb.shape[:2]
    max_cols = max(8, max_cols)
    max_px_rows = max(8, max_px_rows)
    scale = min(max_cols / max(w, 1), max_px_rows / max(h, 1))
    nw = max(2, int(round(w * scale)))
    nh = max(2, int(round(h * scale)))
    # Ensure even pixel height for clean half-block pairing
    if nh % 2 == 1:
        nh = max(2, nh - 1)
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)


def rgb_to_halfblock_text(rgb: np.ndarray) -> Text:
    """Convert an RGB uint8 array into a Rich Text renderable using Unicode half-blocks (▀)."""
    h, w = rgb.shape[:2]
    if h % 2 == 1:
        pad = np.zeros((1, w, 3), dtype=np.uint8)
        rgb = np.vstack([rgb, pad])
        h += 1

    out = Text()
    for y in range(0, h, 2):
        top_row = rgb[y]
        bot_row = rgb[y + 1]
        for x in range(w):
            tr, tg, tb = int(top_row[x, 0]), int(top_row[x, 1]), int(top_row[x, 2])
            br, bg, bb = int(bot_row[x, 0]), int(bot_row[x, 1]), int(bot_row[x, 2])
            out.append("▀", style=f"rgb({tr},{tg},{tb}) on rgb({br},{bg},{bb})")
        if y + 2 < h:
            out.append("\n")
    return out


def _compose_side_by_side(left: np.ndarray, right: np.ndarray, gap: int = 3) -> np.ndarray:
    """Pad two RGB arrays to equal height and stack horizontally with a dark divider."""
    hl, wl = left.shape[:2]
    hr, wr = right.shape[:2]
    h = max(hl, hr)
    if h % 2 == 1:
        h += 1

    def _pad_v(img: np.ndarray, target_h: int) -> np.ndarray:
        ih, iw = img.shape[:2]
        if ih == target_h:
            return img
        top = (target_h - ih) // 2
        bot = target_h - ih - top
        canvas = np.full((target_h, iw, 3), 24, dtype=np.uint8)
        canvas[top : top + ih, :] = img
        return canvas

    pl = _pad_v(left, h)
    pr = _pad_v(right, h)
    divider = np.full((h, gap, 3), 24, dtype=np.uint8)
    if gap >= 3:
        divider[:, gap // 2] = (90, 90, 100)
    return np.hstack([pl, divider, pr])


def render_side_by_side(
    path_a: str | Path,
    path_b: str | Path,
    *,
    cols: int = 84,
    rows: int = 20,
) -> Text:
    """Render two images side-by-side in terminal half-block truecolor."""
    rgb_a, _, _, _ = load_image_rgb(path_a, max_dim=480)
    rgb_b, _, _, _ = load_image_rgb(path_b, max_dim=480)

    gap = 3
    pane_cols = max(12, (cols - gap) // 2)
    pane_px_rows = max(10, rows * 2)

    fa = _fit_rgb(rgb_a, pane_cols, pane_px_rows)
    fb = _fit_rgb(rgb_b, pane_cols, pane_px_rows)
    combined = _compose_side_by_side(fa, fb, gap=gap)
    return rgb_to_halfblock_text(combined)


def render_single_preview(
    path: str | Path,
    *,
    cols: int = 60,
    rows: int = 20,
) -> Text:
    """Render a single image in terminal half-block truecolor."""
    rgb, _, _, _ = load_image_rgb(path, max_dim=480)
    fitted = _fit_rgb(rgb, cols, rows * 2)
    return rgb_to_halfblock_text(fitted)


def build_diff_overlay_rgb(path_a: str | Path, path_b: str | Path) -> tuple[np.ndarray, str]:
    """Align image B onto image A and highlight differing regions (e.g. edited text) in red.

    Returns (overlay_rgb, alignment_note).
    """
    rgb_a, _, _, _ = load_image_rgb(path_a, max_dim=512)
    rgb_b, _, _, _ = load_image_rgb(path_b, max_dim=512)

    ha, wa = rgb_a.shape[:2]
    hb, wb = rgb_b.shape[:2]
    ar_diff = abs(math.log((wa / max(ha, 1)) / (wb / max(hb, 1))))

    valid_mask = np.ones((ha, wa), dtype=bool)
    note = "direct resize alignment"

    if ar_diff >= 0.06:
        ransac = align_pair_ransac(rgb_a, rgb_b, prefer_sift=True)
        if ransac.success and ransac.warped_b is not None and ransac.valid_mask is not None:
            aligned_b = ransac.warped_b
            valid_mask = ransac.valid_mask
            note = f"RANSAC ({ransac.detector}, {ransac.inliers} inliers)"
        else:
            aligned_b = cv2.resize(rgb_b, (wa, ha), interpolation=cv2.INTER_AREA)
    else:
        aligned_b = cv2.resize(rgb_b, (wa, ha), interpolation=cv2.INTER_AREA)

    blur_a = cv2.GaussianBlur(rgb_a, (3, 3), 0).astype(np.float32)
    blur_b = cv2.GaussianBlur(aligned_b, (3, 3), 0).astype(np.float32)
    diff = np.abs(blur_a - blur_b).mean(axis=2)

    # Dimmed grayscale base so red diff highlights pop unmistakably
    gray_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY)
    base = np.stack([gray_a, gray_a, gray_a], axis=2).astype(np.float32) * 0.55

    # Unmapped regions (e.g. caption bar or crop outside overlap) tinted cyan/blue
    unmapped = ~valid_mask
    if unmapped.any():
        base[unmapped, 0] = base[unmapped, 0] * 0.4 + 30
        base[unmapped, 1] = base[unmapped, 1] * 0.5 + 90
        base[unmapped, 2] = np.minimum(255.0, base[unmapped, 2] * 0.6 + 150)

    # Strong pixel diffs (edited text / overlays) highlighted in vivid red/magenta
    heat = np.clip((diff - 22.0) / 70.0, 0.0, 1.0)
    heat[~valid_mask] = 0.0
    overlay = base.copy()
    overlay[:, :, 0] = np.clip(base[:, :, 0] * (1.0 - heat) + 255.0 * heat, 0, 255)
    overlay[:, :, 1] = np.clip(base[:, :, 1] * (1.0 - heat) + 35.0 * heat, 0, 255)
    overlay[:, :, 2] = np.clip(base[:, :, 2] * (1.0 - heat) + 95.0 * heat, 0, 255)

    return overlay.astype(np.uint8), note


def render_diff_preview(
    path_a: str | Path,
    path_b: str | Path,
    *,
    cols: int = 84,
    rows: int = 20,
) -> tuple[Text, str]:
    """Render reference image on the left and diff-heatmap overlay on the right."""
    rgb_a, _, _, _ = load_image_rgb(path_a, max_dim=480)
    diff_rgb, note = build_diff_overlay_rgb(path_a, path_b)

    gap = 3
    pane_cols = max(12, (cols - gap) // 2)
    pane_px_rows = max(10, rows * 2)

    fa = _fit_rgb(rgb_a, pane_cols, pane_px_rows)
    fd = _fit_rgb(diff_rgb, pane_cols, pane_px_rows)
    combined = _compose_side_by_side(fa, fd, gap=gap)
    return rgb_to_halfblock_text(combined), note
