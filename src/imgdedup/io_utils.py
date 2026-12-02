"""Image discovery, hashing, and safe decoding utilities."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageFile, ImageOps

# Keep Pillow strict so decoder stream errors (e.g., broken/truncated streams) never
# silently produce mostly-black frames; load_image_rgb raises per-image decodermaxblock
# (capped safely) for arithmetic-coded (SOF9) JPEGs and falls back to OpenCV on OSError.
ImageFile.LOAD_TRUNCATED_IMAGES = False

# Safe resource bounds against decompression bombs and oversized decoder buffers
MAX_IMAGE_PIXELS = 89_478_485  # Matches Pillow's safe default (~89.5M px)
MAX_DECODER_BLOCK_BYTES = 64 * 1024 * 1024  # 64 MiB cap per decoder stream
MAX_CV2_FILE_BYTES = 128 * 1024 * 1024  # 128 MiB cap for OpenCV fallback buffer
if Image.MAX_IMAGE_PIXELS is None or Image.MAX_IMAGE_PIXELS > MAX_IMAGE_PIXELS:
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[PX^_][^\x1b]*\x1b\\|[@-Z\\-_])"
)

# Register optional modern format plugins (HEIF/AVIF, JPEG XL) when installed.
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

try:
    import pillow_jxl  # noqa: F401
except ImportError:
    pass

try:
    from blake3 import blake3 as _blake3_hasher
except ImportError:
    _blake3_hasher = None


SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".jxl",
        ".avif",
        ".heic",
        ".heif",
        ".bmp",
        ".tif",
        ".tiff",
        ".gif",
    }
)


def is_supported_image(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def sanitize_for_terminal(text: str) -> str:
    """Strip ANSI/OSC/DCS escape sequences and escape C0/C1 control chars for safe display."""
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    out: list[str] = []
    for ch in cleaned:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            if ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(f"\\x{code:02x}")
        else:
            out.append(ch)
    return "".join(out)


def discover_images(
    roots: Iterable[Path],
    *,
    recursive: bool = True,
    include_hidden: bool = False,
    exclude_dirs: set[str] | None = None,
    errors: list[str] | None = None,
) -> list[Path]:
    """Discover supported regular image files under directories or file paths (never following symlinks)."""
    excluded = {".git", "__pycache__", "_imgdedup_quarantine"}
    if exclude_dirs:
        excluded.update(exclude_dirs)

    def _record_err(msg: str) -> None:
        if errors is not None:
            errors.append(msg)

    found: dict[str, Path] = {}
    for raw_root in roots:
        expanded = raw_root.expanduser()
        if expanded.is_symlink():
            if not expanded.is_dir():
                _record_err(f"Skipped symlinked file root: {expanded}")
                continue
        if not expanded.exists():
            _record_err(f"Root path does not exist: {expanded}")
            continue
        root = expanded.resolve()
        if root.is_file():
            if is_supported_image(root):
                found[str(root)] = root
            continue

        if not recursive:
            try:
                entries = sorted(root.iterdir())
            except OSError as exc:
                _record_err(f"Cannot read directory {root}: {exc}")
                continue
            for entry in entries:
                if not include_hidden and entry.name.startswith("."):
                    continue
                if entry.is_symlink():
                    continue
                if entry.is_file() and is_supported_image(entry):
                    resolved = entry.resolve()
                    found[str(resolved)] = resolved
            continue

        def _on_walk_error(exc: OSError) -> None:
            _record_err(f"Walk error at {getattr(exc, 'filename', root)}: {exc}")

        for dirpath, dirnames, filenames in os.walk(
            root, followlinks=False, onerror=_on_walk_error
        ):
            base = Path(dirpath)
            # Prune hidden, excluded, and symlinked directories in-place
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in excluded
                and (include_hidden or not d.startswith("."))
                and not (base / d).is_symlink()
            )
            for fname in sorted(filenames):
                if not include_hidden and fname.startswith("."):
                    continue
                fpath = base / fname
                if fpath.is_symlink():
                    continue
                if is_supported_image(fpath) and fpath.is_file():
                    resolved = fpath.resolve()
                    found[str(resolved)] = resolved

    return list(found.values())


def active_hash_prefix() -> str:
    """Return the active content-hash prefix ('b3:' if blake3 is installed, else 'sha256:')."""
    return "b3:" if _blake3_hasher is not None else "sha256:"


def compute_content_hash(
    path: Path,
    chunk_size: int = 1 << 20,
    *,
    algorithm: str | None = None,
) -> str:
    """Compute a fast cryptographic content hash (BLAKE3 if available, else SHA-256)."""
    if algorithm == "sha256" or (algorithm is None and _blake3_hasher is None):
        hasher = hashlib.sha256()
        prefix = "sha256:"
    elif algorithm in (None, "b3"):
        if _blake3_hasher is None:
            raise RuntimeError("blake3 is not installed to compute/verify b3: hashes")
        hasher = _blake3_hasher()
        prefix = "b3:"
    else:
        raise ValueError(f"Unsupported hash algorithm: {algorithm!r}")

    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            hasher.update(chunk)
    return prefix + hasher.hexdigest()


def verify_content_hash(path: Path, expected: str) -> bool:
    """Verify `path` matches a stored prefixed content hash ('b3:...' or 'sha256:...')."""
    if ":" not in expected:
        return False
    prefix, _ = expected.split(":", 1)
    if prefix not in ("b3", "sha256"):
        return False
    try:
        actual = compute_content_hash(path, algorithm=prefix)
    except (OSError, RuntimeError, ValueError):
        return False
    return hmac.compare_digest(actual, expected)


def _normalize_high_bit_depth(img: Image.Image) -> Image.Image:
    """Convert 16-bit/32-bit/float Pillow modes to uint8 'L' without clamping >255 to white."""
    if img.mode.startswith("I;16"):
        arr = np.asarray(img)
        u8 = (np.clip(arr.astype(np.int64), 0, 65535) >> 8).astype(np.uint8)
        return Image.fromarray(u8, mode="L")
    if img.mode == "I":
        arr = np.asarray(img, dtype=np.int64)
        lo, hi = int(arr.min(initial=0)), int(arr.max(initial=0))
        if lo >= 0 and hi <= 255:
            u8 = arr.astype(np.uint8)
        elif lo >= 0 and hi <= 65535:
            u8 = (arr >> 8).astype(np.uint8)
        elif hi > lo:
            u8 = np.clip((arr - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        else:
            u8 = np.zeros(arr.shape, dtype=np.uint8)
        return Image.fromarray(u8, mode="L")
    if img.mode == "F":
        arr_f = np.nan_to_num(np.asarray(img, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        lo_f, hi_f = float(arr_f.min(initial=0.0)), float(arr_f.max(initial=0.0))
        if lo_f >= 0.0 and hi_f <= 1.0:
            u8 = np.clip(arr_f * 255.0, 0.0, 255.0).astype(np.uint8)
        elif lo_f >= 0.0 and hi_f <= 255.0:
            u8 = np.clip(arr_f, 0.0, 255.0).astype(np.uint8)
        elif hi_f > lo_f:
            u8 = np.clip((arr_f - lo_f) * (255.0 / (hi_f - lo_f)), 0.0, 255.0).astype(np.uint8)
        else:
            u8 = np.zeros(arr_f.shape, dtype=np.uint8)
        return Image.fromarray(u8, mode="L")
    return img


def _load_image_rgb_cv2(
    path: Path,
    *,
    max_dim: int | None = None,
    fmt_hint: str = "",
) -> tuple[np.ndarray, int, int, str] | None:
    """Fallback decoder using OpenCV (handles full-buffer JPEG / quirky web files)."""
    try:
        file_size = path.stat().st_size
    except OSError:
        return None
    if file_size <= 0 or file_size > MAX_CV2_FILE_BYTES:
        return None

    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        return None
    # IMREAD_COLOR applies EXIF orientation automatically and handles grayscale/BGR cleanly
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return None
    orig_h, orig_w = bgr.shape[:2]
    if orig_w <= 0 or orig_h <= 0 or (orig_w * orig_h) > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image exceeds safe pixel limit ({orig_w}x{orig_h} > {MAX_IMAGE_PIXELS} pixels)"
        )
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if max_dim is not None and max(orig_w, orig_h) > max_dim:
        scale = max_dim / max(orig_w, orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    fmt = fmt_hint or path.suffix.lstrip(".").upper()
    return np.ascontiguousarray(rgb, dtype=np.uint8), orig_w, orig_h, fmt


def load_image_rgb(
    path: Path | str,
    *,
    max_dim: int | None = None,
) -> tuple[np.ndarray, int, int, str]:
    """Load an image into an RGB uint8 NumPy array, handling EXIF rotation, 16-bit modes, and alpha.

    Returns (rgb_array, original_width, original_height, format_str).
    """
    p = Path(path)
    try:
        file_size = p.stat().st_size
    except OSError:
        file_size = 0

    fmt_hint = p.suffix.lstrip(".").upper()
    try:
        with Image.open(p) as img:
            fmt = (img.format or fmt_hint).upper()
            fmt_hint = fmt
            raw_w, raw_h = img.size
            if raw_w <= 0 or raw_h <= 0 or (raw_w * raw_h) > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"Image exceeds safe pixel limit ({raw_w}x{raw_h} > {MAX_IMAGE_PIXELS} pixels)"
                )
            # Handle animated GIFs/WebP by reading the first frame
            if getattr(img, "is_animated", False):
                img.seek(0)
            # Pillow's default 64 KiB decodermaxblock causes libjpeg's arithmetic (SOF9)
            # decoder to fail mid-stream on JPEGs > 64 KiB. Raising decodermaxblock
            # per-image (with a hard memory cap) feeds compressed streams cleanly.
            if isinstance(img, ImageFile.ImageFile) and file_size > img.decodermaxblock:
                img.decodermaxblock = min(file_size + 4096, MAX_DECODER_BLOCK_BYTES)

            img.load()
            img = ImageOps.exif_transpose(img)
            img = _normalize_high_bit_depth(img)
            orig_w, orig_h = img.size

            if max_dim is not None and max(orig_w, orig_h) > max_dim:
                scale = max_dim / max(orig_w, orig_h)
                new_w = max(1, int(round(orig_w * scale)))
                new_h = max(1, int(round(orig_h * scale)))
                img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

            if img.mode in ("RGBA", "LA", "PA", "RGBa") or (
                img.mode == "P" and "transparency" in img.info
            ):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                rgb_img = bg
            elif img.mode != "RGB":
                rgb_img = img.convert("RGB")
            else:
                rgb_img = img

            arr = np.asarray(rgb_img, dtype=np.uint8)
            return arr, orig_w, orig_h, fmt
    except OSError:
        fallback = _load_image_rgb_cv2(p, max_dim=max_dim, fmt_hint=fmt_hint)
        if fallback is not None:
            return fallback
        raise


def format_bytes(num_bytes: int) -> str:
    """Human-readable file size string."""
    size = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"
