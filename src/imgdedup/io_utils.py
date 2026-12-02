"""Image discovery, hashing, and safe decoding utilities."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageFile, ImageOps

# Allow decoding slightly truncated JPEGs/PNGs commonly found in web downloads.
ImageFile.LOAD_TRUNCATED_IMAGES = True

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


def discover_images(
    roots: Iterable[Path],
    *,
    recursive: bool = True,
    include_hidden: bool = False,
    exclude_dirs: set[str] | None = None,
) -> list[Path]:
    """Discover supported image files under one or more directories or file paths."""
    excluded = {".git", "__pycache__", "_imgdedup_quarantine"}
    if exclude_dirs:
        excluded.update(exclude_dirs)

    found: dict[str, Path] = {}
    for raw_root in roots:
        root = raw_root.expanduser().resolve()
        if not root.exists():
            continue
        if root.is_file():
            if is_supported_image(root):
                found[str(root)] = root
            continue

        if not recursive:
            for entry in sorted(root.iterdir()):
                if not include_hidden and entry.name.startswith("."):
                    continue
                if entry.is_file() and is_supported_image(entry):
                    resolved = entry.resolve()
                    found[str(resolved)] = resolved
            continue

        for dirpath, dirnames, filenames in os.walk(root):
            # Prune hidden and excluded directories in-place
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in excluded and (include_hidden or not d.startswith("."))
            )
            for fname in sorted(filenames):
                if not include_hidden and fname.startswith("."):
                    continue
                fpath = Path(dirpath) / fname
                if is_supported_image(fpath):
                    resolved = fpath.resolve()
                    found[str(resolved)] = resolved

    return list(found.values())


def compute_content_hash(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute a fast cryptographic content hash (BLAKE3 if available, else SHA-256)."""
    if _blake3_hasher is not None:
        hasher = _blake3_hasher()
        prefix = "b3:"
    else:
        hasher = hashlib.sha256()
        prefix = "sha256:"

    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            hasher.update(chunk)
    return prefix + hasher.hexdigest()


def load_image_rgb(
    path: Path | str,
    *,
    max_dim: int | None = None,
) -> tuple[np.ndarray, int, int, str]:
    """Load an image into an RGB uint8 NumPy array, handling EXIF rotation and alpha.

    Returns (rgb_array, original_width, original_height, format_str).
    """
    p = Path(path)
    with Image.open(p) as img:
        fmt = (img.format or p.suffix.lstrip(".")).upper()
        # Handle animated GIFs/WebP by reading the first frame
        if getattr(img, "is_animated", False):
            img.seek(0)
        img = ImageOps.exif_transpose(img)
        orig_w, orig_h = img.size

        if max_dim is not None and max(orig_w, orig_h) > max_dim:
            scale = max_dim / max(orig_w, orig_h)
            new_w = max(1, int(round(orig_w * scale)))
            new_h = max(1, int(round(orig_h * scale)))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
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


def format_bytes(num_bytes: int) -> str:
    """Human-readable file size string."""
    size = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"
