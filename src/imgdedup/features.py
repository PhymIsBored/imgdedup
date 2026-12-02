"""Multi-view perceptual hashing, caption-bar detection, and image profiling."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from imgdedup.models import ImageProfile


def u64_to_i64(val: int) -> int:
    """Convert unsigned 64-bit integer to signed 64-bit integer for SQLite storage."""
    val &= 0xFFFFFFFFFFFFFFFF
    return val - 0x10000000000000000 if val >= 0x8000000000000000 else val


def i64_to_u64(val: int) -> int:
    """Convert signed 64-bit integer from SQLite back to unsigned 64-bit integer."""
    return val & 0xFFFFFFFFFFFFFFFF


def _pack_64bits(bits: np.ndarray) -> int:
    """Pack a flat 64-element boolean array into an unsigned 64-bit Python int."""
    flat = np.asarray(bits, dtype=np.uint8).ravel()[:64]
    packed = np.packbits(flat)
    return int.from_bytes(packed.tobytes(), byteorder="big", signed=False)


def hamming_distance(a: int, b: int) -> int:
    """Bitwise Hamming distance between two 64-bit unsigned integer hashes."""
    return ((a ^ b) & 0xFFFFFFFFFFFFFFFF).bit_count()


def compute_phash(gray: np.ndarray) -> int:
    """Compute a 64-bit DCT perceptual hash (pHash) from a grayscale uint8 image."""
    if gray.size == 0:
        return 0
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    low = dct[:8, :8]
    # Use median of the 63 AC coefficients so global brightness offset doesn't skew hash
    ac = low.ravel()[1:]
    med = float(np.median(ac))
    bits = low.ravel() > med
    # Force DC bit to 0 so brightness-only shifts never flip bit 0
    bits[0] = False
    return _pack_64bits(bits)


def compute_dhash(gray: np.ndarray) -> int:
    """Compute a 64-bit horizontal gradient difference hash (dHash)."""
    if gray.size == 0:
        return 0
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    return _pack_64bits(diff)


def compute_edge_phash(gray: np.ndarray) -> int:
    """Compute a 64-bit pHash on Sobel edge magnitude (robust to tone/colorization shifts)."""
    if gray.size == 0:
        return 0
    h, w = gray.shape
    scale = min(1.0, 256.0 / max(h, w, 1))
    if scale < 1.0:
        work = cv2.resize(
            gray,
            (max(16, int(w * scale)), max(16, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = gray
    blur = cv2.GaussianBlur(work, (3, 3), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    max_val = float(mag.max())
    if max_val > 1e-5:
        mag_u8 = np.clip((mag / max_val) * 255.0, 0, 255).astype(np.uint8)
    else:
        mag_u8 = np.zeros_like(work, dtype=np.uint8)
    return compute_phash(mag_u8)


def detect_caption_bars(rgb: np.ndarray) -> tuple[int, int, bool]:
    """Detect top/bottom solid-background meme caption bars (white or black headers/footers).

    Returns (top_cut_px, bottom_cut_px, has_caption_bar) in coordinates of `rgb`.
    """
    h, w = rgb.shape[:2]
    if h < 64 or w < 64:
        return 0, 0, False

    # Check pixel channel spread (low saturation) + brightness
    c_max = rgb.max(axis=2)
    c_min = rgb.min(axis=2)
    low_sat = (c_max - c_min) <= 26
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    white_mask = low_sat & (gray >= 230)
    black_mask = low_sat & (gray <= 26)

    def _find_bar(from_top: bool) -> int:
        # Check which uniform background color (if any) dominates the outer edge band
        edge_slice = slice(0, max(4, h // 40)) if from_top else slice(h - max(4, h // 40), h)
        w_edge = float(white_mask[edge_slice].mean())
        b_edge = float(black_mask[edge_slice].mean())
        if w_edge >= 0.80:
            bg_mask = white_mask
            is_white_bar = True
        elif b_edge >= 0.80:
            bg_mask = black_mask
            is_white_bar = False
        else:
            return 0

        row_bg = bg_mask.mean(axis=1)
        # Left & right 5% margin strips (text rarely touches extreme horizontal edges)
        margin_w = max(2, int(w * 0.04))
        margin_bg = (
            bg_mask[:, :margin_w].mean(axis=1) + bg_mask[:, w - margin_w :].mean(axis=1)
        ) * 0.5

        max_bar = int(h * 0.45)
        min_bar = int(h * 0.06)

        indices = range(0, max_bar) if from_top else range(h - 1, h - 1 - max_bar, -1)
        last_bar_len = 0
        consecutive_non_bar = 0
        for step, y in enumerate(indices, start=1):
            # A caption bar row is mostly background (even with bold text lines),
            # and its outer margins stay solidly background.
            is_bar_row = (row_bg[y] >= 0.52 and margin_bg[y] >= 0.78) or (row_bg[y] >= 0.85)
            if is_bar_row:
                last_bar_len = step
                consecutive_non_bar = 0
            else:
                consecutive_non_bar += 1
                if consecutive_non_bar >= 3:
                    break

        if last_bar_len < min_bar:
            return 0

        # Verify the bar region itself is predominantly background with actual text ink,
        # separated from a visually distinct body by a real horizontal seam across the width
        # (avoids chopping illustrations on white/black backgrounds or flat UI headers).
        if from_top:
            bar_region = bg_mask[:last_bar_len]
            bar_gray = gray[:last_bar_len]
            body_region = bg_mask[last_bar_len:]
            after_band = bg_mask[last_bar_len : min(h, last_bar_len + 4)]
            border_prev = gray[max(0, last_bar_len - 2)].astype(np.float32)
            border_next = gray[min(h - 1, last_bar_len + 2)].astype(np.float32)
        else:
            bar_region = bg_mask[h - last_bar_len :]
            bar_gray = gray[h - last_bar_len :]
            body_region = bg_mask[: h - last_bar_len]
            after_band = bg_mask[max(0, h - last_bar_len - 4) : h - last_bar_len]
            border_prev = gray[min(h - 1, h - last_bar_len + 2)].astype(np.float32)
            border_next = gray[max(0, h - last_bar_len - 2)].astype(np.float32)

        bar_bg_frac = float(bar_region.mean())
        body_bg_frac = float(body_region.mean()) if body_region.size else 1.0
        after_bg_frac = float(after_band.mean()) if after_band.size else 1.0
        seam_diff = np.abs(border_prev - border_next)
        border_jump = float(seam_diff.mean())
        seam_frac = float((seam_diff >= 18.0).mean())
        ink_frac = float(
            ((bar_gray <= 120) if is_white_bar else (bar_gray >= 135)).mean()
        )

        if bar_bg_frac < 0.68:
            return 0
        # Require actual high-contrast text ink inside the bar (rejects blank margins)
        if ink_frac < 0.015:
            return 0
        # Body must be visually distinct from the bar background
        if body_bg_frac > 0.52:
            return 0
        # Require a genuine horizontal seam spanning most of the image width
        if seam_frac < 0.50 or after_bg_frac > 0.45:
            return 0
        if (bar_bg_frac - body_bg_frac) < 0.25 and border_jump < 22.0:
            return 0

        return last_bar_len

    top_cut = _find_bar(from_top=True)
    bottom_cut = _find_bar(from_top=False)
    if top_cut + bottom_cut > int(h * 0.60):
        # Guard against degenerate over-cropping
        return 0, 0, False

    has_bar = (top_cut > 0) or (bottom_cut > 0)
    return top_cut, bottom_cut, has_bar


@dataclass(slots=True)
class ExtractedFeatures:
    profile: ImageProfile
    is_monochrome: bool
    has_caption_bar: bool
    caption_bar_top: int
    caption_bar_bottom: int
    entropy: float
    phash_full: int
    dhash_full: int
    phash_center: int
    phash_body: int
    phash_edge: int


def extract_features(rgb: np.ndarray) -> ExtractedFeatures:
    """Extract multi-view perceptual hashes and lightweight image profile stats."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Color / monochrome check
    spread = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
    is_monochrome = bool(float(np.percentile(spread, 95)) < 22.0)

    # Grayscale entropy
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    probs = hist / max(float(hist.sum()), 1.0)
    nz = probs[probs > 0]
    entropy = float(-(nz * np.log2(nz)).sum())

    # Flat-patch ratio (for screenshot vs photo/manga discrimination)
    small = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    blocks = small.reshape(16, 8, 16, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    block_stds = blocks.std(axis=1)
    flat_ratio = float((block_stds < 5.5).mean())

    dark_frac = float((gray <= 40).mean())
    white_frac = float((gray >= 215).mean())
    bimodal_bw = dark_frac + white_frac
    edges = cv2.Canny(small, 60, 160)
    edge_density = float((edges > 0).mean())

    # Detect meme caption bars
    top_cut, bottom_cut, has_caption_bar = detect_caption_bars(rgb)

    # Multi-view perceptual hashes
    phash_full = compute_phash(gray)
    dhash_full = compute_dhash(gray)

    # Center crop (removes top/bottom 12% and left/right 10% — skips border overlays and matches ~20% crops)
    y0, y1 = int(h * 0.12), max(int(h * 0.12) + 8, int(h * 0.88))
    x0, x1 = int(w * 0.10), max(int(w * 0.10) + 8, int(w * 0.90))
    center_crop = gray[y0:min(h, y1), x0:min(w, x1)]
    phash_center = compute_phash(center_crop)

    # Body hash (caption bars trimmed if detected; otherwise same as full)
    if has_caption_bar:
        body = gray[top_cut : h - bottom_cut, :]
        phash_body = compute_phash(body) if body.shape[0] >= 16 else phash_full
    else:
        phash_body = phash_full

    phash_edge = compute_edge_phash(gray)

    # Classify profile
    is_manga_like = (
        is_monochrome
        and white_frac >= 0.18
        and dark_frac >= 0.04
        and flat_ratio < 0.78
        and (
            (bimodal_bw >= 0.55 and edge_density >= 0.04)
            or (bimodal_bw >= 0.35 and edge_density >= 0.20)
        )
    )
    is_screenshot_like = (flat_ratio >= 0.75 and entropy < 4.5) or (
        entropy < 4.2
        and (white_frac >= 0.75 or dark_frac >= 0.75)
        and edge_density <= 0.15
    )

    if has_caption_bar:
        profile = ImageProfile.MEME
    elif is_manga_like:
        profile = ImageProfile.MANGA
    elif is_screenshot_like:
        profile = ImageProfile.SCREENSHOT
    else:
        profile = ImageProfile.PHOTO

    return ExtractedFeatures(
        profile=profile,
        is_monochrome=is_monochrome,
        has_caption_bar=has_caption_bar,
        caption_bar_top=top_cut,
        caption_bar_bottom=bottom_cut,
        entropy=entropy,
        phash_full=phash_full,
        dhash_full=dhash_full,
        phash_center=phash_center,
        phash_body=phash_body,
        phash_edge=phash_edge,
    )
