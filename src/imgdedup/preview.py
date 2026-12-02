"""Terminal image & aligned diff-heatmap rendering (Kitty TGP -> Sixel -> Half-block fallback)."""

from __future__ import annotations

import importlib.util
import math
import sys
import threading
from collections import OrderedDict
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image as PILImage
from rich.text import Text

from imgdedup.io_utils import load_image_rgb
from imgdedup.verify_cpu import align_pair_ransac


class ImageProtocol(str, Enum):
    """Terminal image rendering protocol."""

    AUTO = "auto"
    KITTY = "kitty"
    SIXEL = "sixel"
    HALFBLOCK = "halfblock"


def textual_image_available() -> bool:
    """Return True if the `textual-image` package is importable."""
    return importlib.util.find_spec("textual_image") is not None


def is_interactive_tty() -> bool:
    """Return True when both stdin and stdout are attached to an interactive TTY."""
    try:
        return bool(
            sys.__stdin__
            and sys.__stdout__
            and sys.__stdin__.isatty()
            and sys.__stdout__.isatty()
        )
    except (AttributeError, ValueError, OSError):
        return False


def ensure_probe_seeded() -> None:
    """Seed textual-image's cached probe result if not already probed.

    Prevents `textual_image` from trying to read stdin after Textual has already
    started its input loop (or when running headless/non-TTY).
    """
    if not textual_image_available():
        return
    from textual_image._terminal import CellSize, TerminalCapabilities, probe_terminal

    if not hasattr(probe_terminal, "_result"):
        setattr(
            probe_terminal,
            "_result",
            TerminalCapabilities(CellSize(10, 20), sixel=False, tgp=False),
        )


def detect_image_protocol(
    preferred: ImageProtocol = ImageProtocol.AUTO,
    *,
    allow_probe: bool = True,
) -> ImageProtocol:
    """Resolve the active terminal image protocol: Kitty -> Sixel -> Half-block.

    Must be called BEFORE Textual takes ownership of stdin when `allow_probe=True`.
    """
    if preferred == ImageProtocol.HALFBLOCK:
        return ImageProtocol.HALFBLOCK

    if not textual_image_available():
        return ImageProtocol.HALFBLOCK

    # Explicit Kitty or Sixel selection
    if preferred in (ImageProtocol.KITTY, ImageProtocol.SIXEL):
        if allow_probe and is_interactive_tty():
            try:
                from textual_image._terminal import probe_terminal

                probe_terminal()
            except Exception:
                ensure_probe_seeded()
        else:
            ensure_probe_seeded()
        return preferred

    # AUTO mode: probe terminal capabilities (Kitty TGP -> Sixel -> Half-block)
    if not allow_probe or not is_interactive_tty():
        return ImageProtocol.HALFBLOCK

    try:
        from textual_image._terminal import probe_terminal

        caps = probe_terminal()
    except Exception:
        ensure_probe_seeded()
        return ImageProtocol.HALFBLOCK

    if caps.tgp:
        return ImageProtocol.KITTY
    if caps.sixel:
        return ImageProtocol.SIXEL
    return ImageProtocol.HALFBLOCK


DEFAULT_PREVIEW_MAX_DIM = 900
DEFAULT_DIFF_MAX_DIM = 720

_CACHE_LOCK = threading.Lock()
_RGB_CACHE: OrderedDict[tuple[str, int, int, int], np.ndarray] = OrderedDict()
_DIFF_CACHE: OrderedDict[
    tuple[str, int, int, str, int, int, int], tuple[np.ndarray, str]
] = OrderedDict()
_IN_FLIGHT_RGB: dict[tuple[str, int, int, int], threading.Event] = {}
_RGB_CACHE_MAX = 48
_DIFF_CACHE_MAX = 24
DEFAULT_HALFBLOCK_MAX_DIM = 512


def clear_preview_caches() -> None:
    """Clear in-memory decoded preview & diff caches."""
    with _CACHE_LOCK:
        _RGB_CACHE.clear()
        _DIFF_CACHE.clear()


def _path_cache_id(path: str | Path) -> tuple[str, int, int]:
    p = Path(path).expanduser().resolve()
    try:
        st = p.stat()
        mtime_ns = st.st_mtime_ns
        file_size = st.st_size
    except OSError:
        mtime_ns = 0
        file_size = 0
    return str(p), mtime_ns, file_size


def _freeze_rgb(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.uint8)
    out.setflags(write=False)
    return out


def _resize_max_dim(rgb: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    if max(h, w) <= max_dim:
        return rgb
    scale = max_dim / max(h, w, 1)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)


def is_preview_cached(path: str | Path, *, max_dim: int = DEFAULT_PREVIEW_MAX_DIM) -> bool:
    """Return True if a usable decoded preview for `path` is already warm in the LRU cache."""
    p_str, mtime_ns, file_size = _path_cache_id(path)
    with _CACHE_LOCK:
        if (p_str, mtime_ns, file_size, max_dim) in _RGB_CACHE:
            return True
        return any(
            k_path == p_str
            and k_mtime == mtime_ns
            and k_size == file_size
            and k_dim >= max_dim
            for (k_path, k_mtime, k_size, k_dim) in _RGB_CACHE
        )


def is_diff_cached(
    path_a: str | Path,
    path_b: str | Path,
    *,
    max_dim: int = DEFAULT_DIFF_MAX_DIM,
) -> bool:
    """Return True if the diff overlay for (path_a, path_b) is already warm in the LRU cache."""
    pa, ma, sa = _path_cache_id(path_a)
    pb, mb, sb = _path_cache_id(path_b)
    with _CACHE_LOCK:
        return (pa, ma, sa, pb, mb, sb, max_dim) in _DIFF_CACHE


def load_cached_rgb(path: str | Path, *, max_dim: int = DEFAULT_PREVIEW_MAX_DIM) -> np.ndarray:
    """Load an RGB preview array with thread-safe LRU caching, in-flight dedup, and downscale reuse."""
    p_str, mtime_ns, file_size = _path_cache_id(path)
    exact_key = (p_str, mtime_ns, file_size, max_dim)

    while True:
        wait_event: threading.Event | None = None
        base_rgb: np.ndarray | None = None
        own_event: threading.Event | None = None

        with _CACHE_LOCK:
            cached = _RGB_CACHE.get(exact_key)
            if cached is not None:
                _RGB_CACHE.move_to_end(exact_key)
                return cached

            # Reuse any larger cached decode of the same file instead of hitting disk again
            larger_key = None
            larger_dim = None
            for key in _RGB_CACHE:
                if (
                    key[0] == p_str
                    and key[1] == mtime_ns
                    and key[2] == file_size
                    and key[3] > max_dim
                ):
                    if larger_dim is None or key[3] < larger_dim:
                        larger_dim = key[3]
                        larger_key = key
            if larger_key is not None:
                base_rgb = _RGB_CACHE[larger_key]
                _RGB_CACHE.move_to_end(larger_key)
            else:
                # If another thread is already decoding this file at >= max_dim, wait for it
                for ikey, ev in _IN_FLIGHT_RGB.items():
                    if (
                        ikey[0] == p_str
                        and ikey[1] == mtime_ns
                        and ikey[2] == file_size
                        and ikey[3] >= max_dim
                    ):
                        wait_event = ev
                        break
                if wait_event is None:
                    own_event = threading.Event()
                    _IN_FLIGHT_RGB[exact_key] = own_event

        if wait_event is not None:
            wait_event.wait()
            continue

        if base_rgb is not None:
            rgb = _freeze_rgb(_resize_max_dim(base_rgb, max_dim))
            with _CACHE_LOCK:
                _RGB_CACHE[exact_key] = rgb
                _RGB_CACHE.move_to_end(exact_key)
                while len(_RGB_CACHE) > _RGB_CACHE_MAX:
                    _RGB_CACHE.popitem(last=False)
            return rgb

        try:
            raw_rgb, _, _, _ = load_image_rgb(p_str, max_dim=max_dim)
            rgb = _freeze_rgb(raw_rgb)
            with _CACHE_LOCK:
                _RGB_CACHE[exact_key] = rgb
                _RGB_CACHE.move_to_end(exact_key)
                while len(_RGB_CACHE) > _RGB_CACHE_MAX:
                    _RGB_CACHE.popitem(last=False)
            return rgb
        finally:
            if own_event is not None:
                with _CACHE_LOCK:
                    _IN_FLIGHT_RGB.pop(exact_key, None)
                own_event.set()


def load_preview_pil(path: str | Path, *, max_dim: int = DEFAULT_PREVIEW_MAX_DIM) -> PILImage.Image:
    """Decode an image via `load_cached_rgb` (EXIF/JXL/HEIF/alpha safe) as a PIL RGB Image."""
    rgb = load_cached_rgb(path, max_dim=max_dim)
    return PILImage.fromarray(rgb, mode="RGB")


def _fit_rgb(rgb: np.ndarray, max_cols: int, max_px_rows: int) -> np.ndarray:
    """Resize RGB array to fit inside (max_cols, max_px_rows) keeping aspect ratio."""
    h, w = rgb.shape[:2]
    max_cols = max(2, max_cols)
    max_px_rows = max(2, max_px_rows)
    scale = min(max_cols / max(w, 1), max_px_rows / max(h, 1))
    nw = max(2, min(max_cols, int(round(w * scale))))
    nh = max(2, min(max_px_rows, int(round(h * scale))))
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
    rgb_a = load_cached_rgb(path_a, max_dim=DEFAULT_HALFBLOCK_MAX_DIM)
    rgb_b = load_cached_rgb(path_b, max_dim=DEFAULT_HALFBLOCK_MAX_DIM)

    gap = 3 if cols >= 16 else 1
    pane_cols = max(2, (cols - gap) // 2)
    pane_px_rows = max(4, rows * 2)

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
    rgb = load_cached_rgb(path, max_dim=DEFAULT_HALFBLOCK_MAX_DIM)
    fitted = _fit_rgb(rgb, cols, rows * 2)
    return rgb_to_halfblock_text(fitted)


def build_diff_overlay_rgb(
    path_a: str | Path,
    path_b: str | Path,
    *,
    max_dim: int = DEFAULT_DIFF_MAX_DIM,
) -> tuple[np.ndarray, str]:
    """Align image B onto image A and highlight differing regions (e.g. edited text) in red.

    Returns (overlay_rgb, alignment_note). Results are cached in an in-memory LRU cache.
    """
    pa, ma, sa = _path_cache_id(path_a)
    pb, mb, sb = _path_cache_id(path_b)
    diff_key = (pa, ma, sa, pb, mb, sb, max_dim)

    with _CACHE_LOCK:
        cached = _DIFF_CACHE.get(diff_key)
        if cached is not None:
            _DIFF_CACHE.move_to_end(diff_key)
            return cached

    rgb_a = load_cached_rgb(path_a, max_dim=max_dim)
    rgb_b = load_cached_rgb(path_b, max_dim=max_dim)

    ha, wa = rgb_a.shape[:2]
    hb, wb = rgb_b.shape[:2]
    ar_diff = abs(math.log((wa / max(ha, 1)) / (wb / max(hb, 1))))

    valid_mask = np.ones((ha, wa), dtype=bool)
    note = "direct resize alignment"

    blur_a = cv2.GaussianBlur(rgb_a, (3, 3), 0).astype(np.float32)
    direct_b = cv2.resize(rgb_b, (wa, ha), interpolation=cv2.INTER_AREA)
    direct_diff = np.abs(
        blur_a - cv2.GaussianBlur(direct_b, (3, 3), 0).astype(np.float32)
    ).mean(axis=2)

    # Use RANSAC alignment for aspect-ratio mismatches (caption bars, asymmetric crops)
    # AND for aspect-preserving crops where direct resize produces widespread misalignment.
    direct_misaligned = float((direct_diff > 28.0).mean()) > 0.12
    aligned_b = direct_b
    diff = direct_diff

    if ar_diff >= 0.06 or direct_misaligned:
        ransac = align_pair_ransac(rgb_a, rgb_b, prefer_sift=True)
        if (
            ransac.success
            and ransac.warped_b is not None
            and ransac.valid_mask is not None
            and min(ransac.overlap_a, ransac.overlap_b) >= 0.25
        ):
            warped_diff = np.abs(
                blur_a - cv2.GaussianBlur(ransac.warped_b, (3, 3), 0).astype(np.float32)
            ).mean(axis=2)
            # Adopt RANSAC alignment when aspect ratio differs or when it reduces overlap diff
            if ar_diff >= 0.06 or float(np.median(warped_diff[ransac.valid_mask])) < float(
                np.median(direct_diff[ransac.valid_mask])
            ):
                aligned_b = ransac.warped_b
                valid_mask = ransac.valid_mask
                diff = warped_diff
                note = f"RANSAC ({ransac.detector}, {ransac.inliers} inliers)"

    # Dimmed grayscale base so red diff highlights pop unmistakably
    gray_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY)
    base = np.stack([gray_a, gray_a, gray_a], axis=2).astype(np.float32) * 0.55

    # Unmapped regions (e.g. caption bar or crop outside overlap) tinted cyan/blue
    unmapped = ~valid_mask
    if unmapped.any():
        base[unmapped, 0] = base[unmapped, 0] * 0.4 + 30
        base[unmapped, 1] = base[unmapped, 1] * 0.5 + 90
        base[unmapped, 2] = np.minimum(255.0, base[unmapped, 2] * 0.6 + 150)

    # Erode interior warp-boundary pixels for the red heatmap so cv2.warpAffine's
    # black border cannot create a spurious red fringe around the cyan crop region.
    if unmapped.any():
        padded_mask = np.pad(valid_mask.astype(np.uint8), 2, mode="constant", constant_values=1)
        heat_mask = cv2.erode(padded_mask, np.ones((5, 5), dtype=np.uint8))[2:-2, 2:-2] > 0
    else:
        heat_mask = valid_mask

    # Strong pixel diffs (edited text / overlays) highlighted in vivid red/magenta
    heat = np.clip((diff - 22.0) / 70.0, 0.0, 1.0)
    heat[~heat_mask] = 0.0
    overlay = base.copy()
    overlay[:, :, 0] = np.clip(base[:, :, 0] * (1.0 - heat) + 255.0 * heat, 0, 255)
    overlay[:, :, 1] = np.clip(base[:, :, 1] * (1.0 - heat) + 35.0 * heat, 0, 255)
    overlay[:, :, 2] = np.clip(base[:, :, 2] * (1.0 - heat) + 95.0 * heat, 0, 255)

    result = (_freeze_rgb(overlay), note)
    with _CACHE_LOCK:
        _DIFF_CACHE[diff_key] = result
        _DIFF_CACHE.move_to_end(diff_key)
        while len(_DIFF_CACHE) > _DIFF_CACHE_MAX:
            _DIFF_CACHE.popitem(last=False)
    return result


def build_diff_overlay_pil(
    path_a: str | Path,
    path_b: str | Path,
    *,
    max_dim: int = DEFAULT_DIFF_MAX_DIM,
) -> tuple[PILImage.Image, str]:
    """Return the aligned diff-heatmap overlay as a PIL RGB Image."""
    overlay, note = build_diff_overlay_rgb(path_a, path_b, max_dim=max_dim)
    return PILImage.fromarray(overlay, mode="RGB"), note


def render_diff_preview(
    path_a: str | Path,
    path_b: str | Path,
    *,
    cols: int = 84,
    rows: int = 20,
) -> tuple[Text, str]:
    """Render reference image on the left and diff-heatmap overlay on the right (half-block)."""
    rgb_a = load_cached_rgb(path_a, max_dim=DEFAULT_HALFBLOCK_MAX_DIM)
    diff_rgb, note = build_diff_overlay_rgb(path_a, path_b, max_dim=DEFAULT_HALFBLOCK_MAX_DIM)

    gap = 3 if cols >= 16 else 1
    pane_cols = max(2, (cols - gap) // 2)
    pane_px_rows = max(4, rows * 2)

    fa = _fit_rgb(rgb_a, pane_cols, pane_px_rows)
    fd = _fit_rgb(diff_rgb, pane_cols, pane_px_rows)
    combined = _compose_side_by_side(fa, fd, gap=gap)
    return rgb_to_halfblock_text(combined), note


def sanitize_sixel_for_foot(sixel_data: str) -> str:
    """Fix Sixel padding artifacts in strict VT340 terminals like `foot`.

    `textual-image` emits `P2=0` (fill unset background bits with Color Register #0, which is
    the image's most frequent color — often white or grey) and appends a trailing `-` graphics
    newline right before ST (`\\x1b\\\\`). Together these cause `foot` to paint a white/grey bar
    underneath images whenever height % 6 != 0 or at the trailing band.

    Switching to `P2=1` (transparent unset bits — safe because pass 0 sets all real pixel bits
    across every opaque column) and stripping the trailing `-` eliminates the bar cleanly.
    """
    if sixel_data.startswith("\x1bP0;0;0q"):
        sixel_data = "\x1bP0;1;0q" + sixel_data[8:]
    if sixel_data.endswith("-\x1b\\"):
        sixel_data = sixel_data[:-3] + "\x1b\\"
    return sixel_data


_FOOT_SAFE_SIXEL_CLS: Any = None


def get_foot_safe_sixel_widget_class() -> Any:
    """Return a SixelImage subclass that sanitizes Sixel streams for `foot`."""
    global _FOOT_SAFE_SIXEL_CLS
    if _FOOT_SAFE_SIXEL_CLS is not None:
        return _FOOT_SAFE_SIXEL_CLS

    from textual.app import ComposeResult
    from textual_image.widget.sixel import Image as SixelImage
    from textual_image.widget.sixel import _ImageSixelImpl

    class _FootSafeSixelImpl(_ImageSixelImpl):
        def _image_to_sixels(
            self,
            image: PILImage.Image,
            sixel_options: Any = None,
            background: Any = None,
        ) -> str:
            raw = super()._image_to_sixels(image, sixel_options, background)
            return sanitize_sixel_for_foot(raw)

    class FootSafeSixelImage(SixelImage, Renderable=SixelImage._Renderable):
        def compose(self) -> ComposeResult:
            yield _FootSafeSixelImpl(self.image, self._sixel_options)

    _FOOT_SAFE_SIXEL_CLS = FootSafeSixelImage
    return FootSafeSixelImage


def compose_side_by_side_pil(
    pil_left: PILImage.Image,
    pil_right: PILImage.Image,
    *,
    gap: int = 16,
    bg_rgb: tuple[int, int, int] = (24, 24, 28),
    divider_rgb: tuple[int, int, int] = (85, 85, 95),
    max_slot_w: int = 780,
    max_slot_h: int = 780,
) -> PILImage.Image:
    """Compose two PIL images into one balanced side-by-side RGB image for atomic Sixel rendering."""

    def _fit(im: PILImage.Image, mw: int, mh: int, *, allow_upscale: bool = False) -> PILImage.Image:
        rgb = im if im.mode == "RGB" else im.convert("RGB")
        scale = min(mw / max(rgb.width, 1), mh / max(rgb.height, 1))
        if not allow_upscale:
            scale = min(1.0, scale)
        if abs(scale - 1.0) > 1e-3:
            nw = max(1, int(round(rgb.width * scale)))
            nh = max(1, int(round(rgb.height * scale)))
            return rgb.resize((nw, nh), PILImage.Resampling.LANCZOS)
        return rgb

    fl = _fit(pil_left, max_slot_w, max_slot_h)
    fr = _fit(pil_right, max_slot_w, max_slot_h)

    slot_w = max(fl.width, fr.width)
    slot_h = max(fl.height, fr.height)
    # Match visual scale when comparing an original against a smaller downscaled copy
    fl = _fit(fl, slot_w, slot_h, allow_upscale=True)
    fr = _fit(fr, slot_w, slot_h, allow_upscale=True)
    total_w = slot_w * 2 + gap
    canvas = PILImage.new("RGB", (total_w, slot_h), bg_rgb)

    # Center each image inside its half-slot
    lx = (slot_w - fl.width) // 2
    ly = (slot_h - fl.height) // 2
    canvas.paste(fl, (lx, ly))

    rx = slot_w + gap + (slot_w - fr.width) // 2
    ry = (slot_h - fr.height) // 2
    canvas.paste(fr, (rx, ry))

    # Draw a subtle vertical divider down the gap center
    if gap >= 4:
        mid = slot_w + gap // 2
        arr = np.asarray(canvas).copy()
        arr[:, max(0, mid - 1) : min(total_w, mid + 1)] = divider_rgb
        canvas = PILImage.fromarray(arr, mode="RGB")

    return canvas
