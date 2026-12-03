"""CPU multi-path image pair verification: robust patch similarity + RANSAC keypoint alignment."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imgdedup.io_utils import load_image_rgb
from imgdedup.models import (
    CandidatePair,
    ImageProfile,
    ImageRecord,
    MatchType,
    ScanProfile,
    VerificationResult,
)


def _extract_keypoints(
    gray: np.ndarray,
    detector_name: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract keypoints + descriptors with a fresh local OpenCV detector (thread-safe)."""
    if detector_name == "sift":
        det = cv2.SIFT_create(nfeatures=750)
    elif detector_name == "akaze":
        det = cv2.AKAZE_create()
    else:
        det = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8)

    kps, des = det.detectAndCompute(gray, None)
    if not kps or des is None:
        empty_pts = np.empty((0, 2), dtype=np.float32)
        empty_pts.setflags(write=False)
        return empty_pts, None

    pts = np.array([kp.pt for kp in kps], dtype=np.float32)
    pts.setflags(write=False)
    des = np.ascontiguousarray(des)
    des.setflags(write=False)
    return pts, des


def _resize_for_patches(rgb: np.ndarray, *, max_side: int = 384, grid: int = 12) -> np.ndarray:
    """Downscale an RGB image to the canonical patch-comparison size."""
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w, 1))
    if scale >= 1.0:
        return rgb
    nw = max(grid * 4, int(round(w * scale)))
    nh = max(grid * 4, int(round(h * scale)))
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)


def _compact_descriptors(
    detector_name: str,
    des: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Optionally compact SIFT float32 [0..255] integer descriptors to uint8 and precompute L2 norm^2."""
    if des is None or des.size == 0:
        return None, None
    if detector_name == "sift" and des.dtype == np.float32:
        norm2 = np.einsum("ij,ij->i", des, des)
        norm2.setflags(write=False)
        if (
            float(des.min()) >= 0.0
            and float(des.max()) <= 255.0
            and np.array_equal(des, np.floor(des))
        ):
            compact = np.ascontiguousarray(des.astype(np.uint8))
            compact.setflags(write=False)
            return compact, norm2
        return des, norm2
    return des, None


def _match_l2_ratio_blas(
    des_b: np.ndarray,
    des_a: np.ndarray,
    *,
    ratio: float,
    norm2_b: np.ndarray | None = None,
    norm2_a: np.ndarray | None = None,
) -> tuple[list[int], list[int]]:
    """Fast GIL-free BLAS SGEMM kNN (k=2) + Lowe ratio test for L2 SIFT descriptors."""
    db = des_b if des_b.dtype == np.float32 else des_b.astype(np.float32)
    da = des_a if des_a.dtype == np.float32 else des_a.astype(np.float32)
    nb = norm2_b if norm2_b is not None else np.einsum("ij,ij->i", db, db)
    na = norm2_a if norm2_a is not None else np.einsum("ij,ij->i", da, da)

    # Squared L2 distances ||b - a||^2 = ||b||^2 + ||a||^2 - 2 b @ a^T
    d2 = nb[:, None] + na[None, :] - 2.0 * (db @ da.T)
    idx2 = np.argpartition(d2, 1, axis=1)[:, :2]
    rows = np.arange(db.shape[0])[:, None]
    vals = d2[rows, idx2]
    swap = vals[:, 0] > vals[:, 1]
    d0 = np.maximum(np.where(swap, vals[:, 1], vals[:, 0]), 0.0)
    d1 = np.maximum(np.where(swap, vals[:, 0], vals[:, 1]), 0.0)
    best_train = np.where(swap, idx2[:, 1], idx2[:, 0])

    # Lowe ratio test: sqrt(d0) < ratio * sqrt(d1) <=> d0 < (ratio^2) * d1
    pass_q = np.flatnonzero(d0 < (ratio * ratio) * d1)
    if pass_q.size == 0:
        return [], []

    q_indices: list[int] = []
    t_indices: list[int] = []
    used_train: set[int] = set()
    for qi in pass_q.tolist():
        ti = int(best_train[qi])
        if ti not in used_train:
            q_indices.append(qi)
            t_indices.append(ti)
            used_train.add(ti)
    return q_indices, t_indices


class CPUVerifierCache:
    """Thread-safe multi-tier bounded LRU cache for decoded images, 384px patch thumbs, and keypoints."""

    def __init__(
        self,
        *,
        max_images: int = 512,
        max_patch_images: int = 2048,
        max_keypoints: int = 4096,
    ) -> None:
        self._max_images = max(16, int(max_images))
        self._max_patch_images = max(self._max_images, int(max_patch_images))
        self._max_keypoints = max(32, int(max_keypoints))
        self._lock = threading.Lock()
        self._images: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._patch_images: OrderedDict[int, np.ndarray] = OrderedDict()
        # (pts, des_compact, norm2, (gray_h, gray_w))
        self._keypoints: OrderedDict[
            tuple[int, str],
            tuple[np.ndarray, np.ndarray | None, np.ndarray | None, tuple[int, int]],
        ] = OrderedDict()

    def _store_patch_locked(self, image_id: int, patch_rgb: np.ndarray) -> np.ndarray:
        existing = self._patch_images.get(image_id)
        if existing is not None:
            self._patch_images.move_to_end(image_id)
            return existing
        self._patch_images[image_id] = patch_rgb
        while len(self._patch_images) > self._max_patch_images:
            self._patch_images.popitem(last=False)
        return patch_rgb

    def get_image(
        self,
        image_id: int,
        path: str | Path,
        *,
        max_dim: int = 640,
    ) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            cached = self._images.get(image_id)
            if cached is not None:
                self._images.move_to_end(image_id)
                return cached

        # Decode and convert outside the lock so worker threads run in parallel
        rgb, _, _, _ = load_image_rgb(path, max_dim=max_dim)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rgb = np.ascontiguousarray(rgb)
        gray = np.ascontiguousarray(gray)
        rgb.setflags(write=False)
        gray.setflags(write=False)
        patch_rgb = _resize_for_patches(rgb, max_side=384)
        if patch_rgb is not rgb:
            patch_rgb = np.ascontiguousarray(patch_rgb)
            patch_rgb.setflags(write=False)
        entry = (rgb, gray)

        with self._lock:
            self._store_patch_locked(image_id, patch_rgb)
            existing = self._images.get(image_id)
            if existing is not None:
                self._images.move_to_end(image_id)
                return existing
            self._images[image_id] = entry
            while len(self._images) > self._max_images:
                self._images.popitem(last=False)
        return entry

    def get_patch_image(
        self,
        image_id: int,
        path: str | Path,
        *,
        max_dim: int = 640,
    ) -> np.ndarray:
        """Return cached read-only <=384px RGB image for fast Path A patch checks."""
        with self._lock:
            cached = self._patch_images.get(image_id)
            if cached is not None:
                self._patch_images.move_to_end(image_id)
                return cached

        # Single decode populates both _images (640px) and _patch_images (384px)
        rgb, _ = self.get_image(image_id, path, max_dim=max_dim)
        with self._lock:
            cached = self._patch_images.get(image_id)
            if cached is not None:
                self._patch_images.move_to_end(image_id)
                return cached
        patch_rgb = _resize_for_patches(rgb, max_side=384)
        if patch_rgb is not rgb:
            patch_rgb = np.ascontiguousarray(patch_rgb)
            patch_rgb.setflags(write=False)
        with self._lock:
            return self._store_patch_locked(image_id, patch_rgb)

    def get_keypoints_entry(
        self,
        image_id: int,
        path: str | Path | None,
        detector_name: str,
        *,
        gray: np.ndarray | None = None,
        max_dim: int = 640,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, tuple[int, int]]:
        """Return cached (pts, des_compact, norm2, (gray_h, gray_w)) without reloading image on cache hit."""
        key = (image_id, detector_name)
        with self._lock:
            cached = self._keypoints.get(key)
            if cached is not None:
                self._keypoints.move_to_end(key)
                return cached

        if gray is None:
            if path is None:
                raise ValueError("Either gray or path must be provided for uncached keypoints")
            _, gray = self.get_image(image_id, path, max_dim=max_dim)

        # Run OpenCV detector outside the lock (GIL-released C++ work)
        pts, des = _extract_keypoints(gray, detector_name)
        des_stored, norm2 = _compact_descriptors(detector_name, des)
        entry = (pts, des_stored, norm2, (int(gray.shape[0]), int(gray.shape[1])))

        with self._lock:
            existing = self._keypoints.get(key)
            if existing is not None:
                self._keypoints.move_to_end(key)
                return existing
            self._keypoints[key] = entry
            while len(self._keypoints) > self._max_keypoints:
                self._keypoints.popitem(last=False)
        return entry

    def get_keypoints(
        self,
        image_id: int,
        gray: np.ndarray,
        detector_name: str,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        pts, des, _, _ = self.get_keypoints_entry(
            image_id, None, detector_name, gray=gray
        )
        if detector_name == "sift" and des is not None and des.dtype != np.float32:
            des_f = np.ascontiguousarray(des.astype(np.float32))
            des_f.setflags(write=False)
            return pts, des_f
        return pts, des

    def clear(self) -> None:
        with self._lock:
            self._images.clear()
            self._patch_images.clear()
            self._keypoints.clear()


@dataclass(slots=True)
class PatchComparisonStats:
    n_valid_patches: int
    n_textured_patches: int
    textured_match_ratio: float
    high_match_ratio: float
    changed_patch_ratio: float
    changed_patch_count: int
    median_sim: float
    p75_sim: float
    mean_color_diff: float
    changed_pixel_frac: float
    diff_edge_density: float
    p95_diff: float
    changed_pixel_count: int = 0
    changed_peak_diff: float = 0.0
    changed_bbox_frac: float = 0.0


def compare_aligned_patches(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    grid: int = 12,
    is_manga: bool = False,
    compute_pixel_diff: bool = True,
) -> PatchComparisonStats:
    """Compare two aligned RGB images via grid patches, ignoring flat background cells."""
    h, w = rgb_a.shape[:2]
    if rgb_b.shape[:2] != (h, w):
        rgb_b = cv2.resize(rgb_b, (w, h), interpolation=cv2.INTER_AREA)

    # Canonicalize working size for speed & consistent patch resolution
    max_side = 384
    scale = min(1.0, max_side / max(h, w, 1))
    if scale < 1.0:
        nw = max(grid * 4, int(round(w * scale)))
        nh = max(grid * 4, int(round(h * scale)))
        a_work = cv2.resize(rgb_a, (nw, nh), interpolation=cv2.INTER_AREA)
        b_work = cv2.resize(rgb_b, (nw, nh), interpolation=cv2.INTER_AREA)
        if valid_mask is not None:
            m_work: np.ndarray | None = (
                cv2.resize(
                    valid_mask.astype(np.uint8),
                    (nw, nh),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )
        else:
            m_work = None
    else:
        a_work = rgb_a
        b_work = rgb_b
        m_work = valid_mask.astype(bool) if valid_mask is not None else None

    nh, nw = a_work.shape[:2]
    all_valid = m_work is None or bool(m_work.all())
    gray_a_u8 = cv2.cvtColor(a_work, cv2.COLOR_RGB2GRAY)
    gray_b_u8 = cv2.cvtColor(b_work, cv2.COLOR_RGB2GRAY)
    gray_a = gray_a_u8.astype(np.float32)
    gray_b = gray_b_u8.astype(np.float32)

    changed_pixel_count = 0
    changed_pixel_frac = 0.0
    p95_diff = 0.0
    changed_peak_diff = 0.0
    diff_edge_density = 0.0
    changed_bbox_frac = 0.0

    if compute_pixel_diff:
        # Light Gaussian blur for pixel diff map to suppress 1px resize/JPEG ringing
        blur_a = cv2.GaussianBlur(a_work, (3, 3), 0).astype(np.float32)
        blur_b = cv2.GaussianBlur(b_work, (3, 3), 0).astype(np.float32)
        diff_map = np.abs(blur_a - blur_b).mean(axis=2)

        # Erode interior warp-boundary pixels of valid_mask so cv2.warpAffine's black
        # border cannot bleed through the 3x3 Gaussian blur / Canny edges into diff stats.
        if not all_valid:
            assert m_work is not None
            padded_mask = np.pad(m_work.astype(np.uint8), 3, mode="constant", constant_values=1)
            diff_mask: np.ndarray | None = (
                cv2.erode(padded_mask, np.ones((7, 7), dtype=np.uint8))[3:-3, 3:-3] > 0
            )
            if not diff_mask.any():
                diff_mask = m_work
            valid_diffs = diff_map[diff_mask]
        else:
            diff_mask = None
            valid_diffs = diff_map.ravel()

        if valid_diffs.size > 0:
            changed_px_mask = (
                (diff_map > 28.0) if diff_mask is None else (diff_mask & (diff_map > 28.0))
            )
            changed_pixel_count = int(changed_px_mask.sum())
            changed_pixel_frac = float(changed_pixel_count) / float(valid_diffs.size)
            p95_diff = float(np.percentile(valid_diffs, 95))
            changed_peak_diff = float(valid_diffs.max())
            if changed_pixel_count > 0:
                # Edge map for checking if differing regions contain sharp text strokes
                edges_union = (
                    (cv2.Canny(gray_a_u8, 60, 160) > 0) | (cv2.Canny(gray_b_u8, 60, 160) > 0)
                )
                diff_edge_density = float(edges_union[changed_px_mask].mean())
                cy, cx = np.nonzero(changed_px_mask)
                bbox_area = float(
                    (int(cy.max()) - int(cy.min()) + 1) * (int(cx.max()) - int(cx.min()) + 1)
                )
                changed_bbox_frac = bbox_area / float(max(valid_diffs.size, 1))
        else:
            changed_pixel_frac = 1.0
            p95_diff = 255.0
            changed_peak_diff = 255.0

    # Vectorized grid evaluation using float64 2D integral images (GIL-free C++ ops)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    ys = np.linspace(0, nh, grid + 1, dtype=int)
    xs = np.linspace(0, nw, grid + 1, dtype=int)
    y0, y1 = ys[:-1], ys[1:]
    x0, x1 = xs[:-1], xs[1:]
    ch = y1 - y0
    cw = x1 - x0
    size_ok = (ch[:, None] >= 4) & (cw[None, :] >= 4)

    def _rect_sums(arr_2d: np.ndarray) -> np.ndarray:
        integ = cv2.integral(arr_2d, sdepth=cv2.CV_64F)
        return (
            integ[np.ix_(y1, x1)]
            - integ[np.ix_(y0, x1)]
            - integ[np.ix_(y1, x0)]
            + integ[np.ix_(y0, x0)]
        )

    # Exact per-pixel mean absolute RGB difference (uint8 absdiff in SIMD -> float32 mean)
    rgb_diff_2d = cv2.absdiff(a_work, b_work).mean(axis=2, dtype=np.float32)

    cell_area = (ch[:, None] * cw[None, :]).astype(np.float64)
    if all_valid:
        cnt = cell_area
        valid_cell = size_ok & (cnt > 0.0)
        ga = gray_a
        gb = gray_b
        rd = rgb_diff_2d
    else:
        assert m_work is not None
        mf = m_work.astype(np.float32)
        cnt = _rect_sums(mf)
        valid_cell = size_ok & (cnt > 0.0) & ((cnt / np.maximum(cell_area, 1.0)) >= 0.60)
        ga = gray_a * mf
        gb = gray_b * mf
        rd = rgb_diff_2d * mf

    n_valid = int(valid_cell.sum())

    sum_a = _rect_sums(ga)
    sum_b = _rect_sums(gb)
    sum_a2 = _rect_sums(ga * ga)
    sum_b2 = _rect_sums(gb * gb)
    sum_ab = _rect_sums(ga * gb)
    sum_rd = _rect_sums(rd)

    safe_cnt = np.where(valid_cell, cnt, 1.0)
    mu_a = sum_a / safe_cnt
    mu_b = sum_b / safe_cnt
    var_a = np.maximum(0.0, sum_a2 / safe_cnt - mu_a * mu_a)
    var_b = np.maximum(0.0, sum_b2 / safe_cnt - mu_b * mu_b)
    std_a = np.sqrt(var_a)
    std_b = np.sqrt(var_b)

    # Ignore mutually flat patches (e.g., blank white/black background)
    textured = valid_cell & (np.maximum(std_a, std_b) >= 9.5)
    n_tex = int(textured.sum())

    if n_tex == 0:
        return PatchComparisonStats(
            n_valid_patches=n_valid,
            n_textured_patches=0,
            textured_match_ratio=0.0,
            high_match_ratio=0.0,
            changed_patch_ratio=0.0,
            changed_patch_count=0,
            median_sim=0.0,
            p75_sim=0.0,
            mean_color_diff=1.0,
            changed_pixel_frac=changed_pixel_frac,
            diff_edge_density=diff_edge_density,
            p95_diff=p95_diff,
            changed_pixel_count=changed_pixel_count,
            changed_peak_diff=changed_peak_diff,
            changed_bbox_frac=changed_bbox_frac,
        )

    ma = mu_a[textured]
    mb = mu_b[textured]
    va = var_a[textured]
    vb = var_b[textured]
    sa = std_a[textured]
    sb = std_b[textured]
    tc = safe_cnt[textured]
    cov = sum_ab[textured] / tc - ma * mb

    ssim = ((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / (
        (ma * ma + mb * mb + c1) * (va + vb + c2)
    )
    ncc = cov / (sa * sb + 1e-4)

    # Weight NCC higher for manga/monochrome to tolerate scan contrast shifts
    sim = (0.35 * ssim + 0.65 * ncc) if is_manga else (0.50 * ssim + 0.50 * ncc)

    # For color images, penalize large chromatic shift even if luminance correlates
    rgb_diff_norm = (sum_rd[textured] / tc) / 255.0
    if not is_manga:
        sim = np.where(
            rgb_diff_norm > 0.16,
            sim - np.minimum(0.45, (rgb_diff_norm - 0.16) * 1.5),
            sim,
        )

    arr = np.clip(sim, -1.0, 1.0).astype(np.float32)

    match_th = 0.78 if is_manga else 0.82
    high_th = 0.91 if is_manga else 0.93
    changed_th = 0.70

    match_mask = arr >= match_th
    match_ratio = float(match_mask.mean())
    high_ratio = float((arr >= high_th).mean())
    changed_mask = arr < changed_th
    changed_count = int(changed_mask.sum())
    changed_ratio = float(changed_mask.mean())
    median_sim = float(np.median(arr))
    p75_sim = float(np.percentile(arr, 75))
    mean_col = float(np.median(rgb_diff_norm[match_mask])) if bool(match_mask.any()) else 1.0

    return PatchComparisonStats(
        n_valid_patches=n_valid,
        n_textured_patches=n_tex,
        textured_match_ratio=match_ratio,
        high_match_ratio=high_ratio,
        changed_patch_ratio=changed_ratio,
        changed_patch_count=changed_count,
        median_sim=median_sim,
        p75_sim=p75_sim,
        mean_color_diff=mean_col,
        changed_pixel_frac=changed_pixel_frac,
        diff_edge_density=diff_edge_density,
        p95_diff=p95_diff,
        changed_pixel_count=changed_pixel_count,
        changed_peak_diff=changed_peak_diff,
        changed_bbox_frac=changed_bbox_frac,
    )


@dataclass(slots=True)
class RansacAlignment:
    success: bool
    detector: str
    inliers: int
    total_matches: int
    inlier_bbox_coverage: float
    scale: float
    rotation_deg: float
    overlap_a: float
    overlap_b: float
    unmapped_top_a: float
    unmapped_bottom_a: float
    unmapped_top_b: float
    unmapped_bottom_b: float
    unmapped_left_a: float = 0.0
    unmapped_right_a: float = 0.0
    unmapped_left_b: float = 0.0
    unmapped_right_b: float = 0.0
    matrix: np.ndarray | None = None
    warped_b: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    min_keypoints: int = 0


def _run_detector_ransac(
    gray_a: np.ndarray | None,
    gray_b: np.ndarray | None,
    rgb_b: np.ndarray | None,
    *,
    detector_name: str,
    allow_rotation: bool = False,
    id_a: int | None = None,
    id_b: int | None = None,
    path_a: str | Path | None = None,
    path_b: str | Path | None = None,
    verifier_cache: CPUVerifierCache | None = None,
) -> RansacAlignment:
    if detector_name == "sift":
        norm = cv2.NORM_L2
        ratio = 0.75
    elif detector_name == "akaze":
        norm = cv2.NORM_HAMMING
        ratio = 0.78
    else:
        norm = cv2.NORM_HAMMING
        ratio = 0.76

    norm2_a: np.ndarray | None = None
    norm2_b: np.ndarray | None = None
    if verifier_cache is not None and id_a is not None:
        pts_a_all, des_a, norm2_a, (ha, wa) = verifier_cache.get_keypoints_entry(
            id_a, path_a, detector_name, gray=gray_a
        )
    else:
        assert gray_a is not None
        ha, wa = gray_a.shape[:2]
        pts_a_all, des_a = _extract_keypoints(gray_a, detector_name)

    if verifier_cache is not None and id_b is not None:
        pts_b_all, des_b, norm2_b, (hb, wb) = verifier_cache.get_keypoints_entry(
            id_b, path_b, detector_name, gray=gray_b
        )
    else:
        assert gray_b is not None
        hb, wb = gray_b.shape[:2]
        pts_b_all, des_b = _extract_keypoints(gray_b, detector_name)

    min_kps = min(int(pts_a_all.shape[0]), int(pts_b_all.shape[0]))

    empty = RansacAlignment(
        success=False,
        detector=detector_name,
        inliers=0,
        total_matches=0,
        inlier_bbox_coverage=0.0,
        scale=1.0,
        rotation_deg=0.0,
        overlap_a=0.0,
        overlap_b=0.0,
        unmapped_top_a=0.0,
        unmapped_bottom_a=0.0,
        unmapped_top_b=0.0,
        unmapped_bottom_b=0.0,
        min_keypoints=min_kps,
    )

    if des_a is None or des_b is None or min_kps < 12:
        return empty

    if detector_name == "sift":
        q_indices, t_indices = _match_l2_ratio_blas(
            des_b, des_a, ratio=ratio, norm2_b=norm2_b, norm2_a=norm2_a
        )
    else:
        matcher = cv2.BFMatcher(norm, crossCheck=False)
        knn = matcher.knnMatch(des_b, des_a, k=2)

        q_indices = []
        t_indices = []
        used_train: set[int] = set()
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < ratio * n.distance and m.trainIdx not in used_train:
                q_indices.append(m.queryIdx)
                t_indices.append(m.trainIdx)
                used_train.add(m.trainIdx)

    n_good = len(q_indices)
    if n_good < 10:
        empty.total_matches = n_good
        return empty

    pts_b = pts_b_all[q_indices].reshape(-1, 1, 2)
    pts_a = pts_a_all[t_indices].reshape(-1, 1, 2)

    matrix, inlier_mask = cv2.estimateAffinePartial2D(
        pts_b,
        pts_a,
        method=cv2.RANSAC,
        ransacReprojThreshold=5.0,
        maxIters=2000,
        confidence=0.99,
    )
    if matrix is None or inlier_mask is None or not np.isfinite(matrix).all():
        empty.total_matches = n_good
        return empty

    mask_bool = inlier_mask.ravel().astype(bool)
    n_inliers = int(mask_bool.sum())
    if n_inliers < 10:
        empty.inliers = n_inliers
        empty.total_matches = n_good
        return empty

    # Extract similarity scale and rotation from 2x3 matrix [[a, -b, tx], [b, a, ty]]
    a00, a01 = float(matrix[0, 0]), float(matrix[0, 1])
    a10, a11 = float(matrix[1, 0]), float(matrix[1, 1])
    scale = math.hypot(a00, a10)
    rotation_deg = math.degrees(math.atan2(a10, a00))

    if not (0.22 <= scale <= 4.5):
        empty.inliers = n_inliers
        empty.total_matches = n_good
        empty.scale = scale
        return empty
    if not allow_rotation and abs(rotation_deg) > 10.0:
        empty.inliers = n_inliers
        empty.total_matches = n_good
        empty.scale = scale
        empty.rotation_deg = rotation_deg
        return empty

    # Verify inliers are spatially spread across the image (prevents tiny shared watermarks!)
    in_pts_a = pts_a[mask_bool].reshape(-1, 2)
    in_pts_b = pts_b[mask_bool].reshape(-1, 2)
    span_a = (
        (float(in_pts_a[:, 0].max() - in_pts_a[:, 0].min()) / max(wa, 1))
        * (float(in_pts_a[:, 1].max() - in_pts_a[:, 1].min()) / max(ha, 1))
    )
    span_b = (
        (float(in_pts_b[:, 0].max() - in_pts_b[:, 0].min()) / max(wb, 1))
        * (float(in_pts_b[:, 1].max() - in_pts_b[:, 1].min()) / max(hb, 1))
    )
    bbox_cov = min(span_a, span_b)

    if bbox_cov < 0.05:
        empty.inliers = n_inliers
        empty.total_matches = n_good
        empty.inlier_bbox_coverage = bbox_cov
        empty.scale = scale
        empty.rotation_deg = rotation_deg
        return empty

    # Lazily fetch rgb_b only after RANSAC succeeds (avoids decoding 640px RGB on ~99% non-matches)
    if rgb_b is None:
        if verifier_cache is not None and id_b is not None and path_b is not None:
            rgb_b, _ = verifier_cache.get_image(id_b, path_b, max_dim=640)
        else:
            raise ValueError("rgb_b is required when verifier_cache is not supplied")

    # Warp rgb_b and an overlap mask into image A's frame
    warped_b = cv2.warpAffine(
        rgb_b,
        matrix,
        (wa, ha),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    ones_b = np.full((hb, wb), 255, dtype=np.uint8)
    valid_u8 = cv2.warpAffine(
        ones_b,
        matrix,
        (wa, ha),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid_mask = valid_u8 > 127

    overlap_a = float(valid_mask.mean())
    # Estimate overlap on B using projected corners of A mapped back via inverse affine
    inv_m = cv2.invertAffineTransform(matrix)
    ones_a = np.full((ha, wa), 255, dtype=np.uint8)
    valid_b = (
        cv2.warpAffine(
            ones_a,
            inv_m,
            (wb, hb),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 127
    )
    overlap_b = float(valid_b.mean())

    # Detect unmapped top/bottom/left/right strips (caption bars or crops)
    def _unmapped_strips(mask: np.ndarray) -> tuple[float, float, float, float]:
        mh, mw = mask.shape[:2]
        row_cov = mask.mean(axis=1)
        ys = np.nonzero(row_cov > 0.25)[0]
        if ys.size == 0:
            top_frac, bottom_frac = 0.0, 0.0
        else:
            top_frac = float(ys[0]) / float(mh)
            bottom_frac = float(mh - 1 - ys[-1]) / float(mh)

        col_cov = mask.mean(axis=0)
        xs = np.nonzero(col_cov > 0.25)[0]
        if xs.size == 0:
            left_frac, right_frac = 0.0, 0.0
        else:
            left_frac = float(xs[0]) / float(mw)
            right_frac = float(mw - 1 - xs[-1]) / float(mw)
        return top_frac, bottom_frac, left_frac, right_frac

    top_a, bot_a, left_a, right_a = _unmapped_strips(valid_mask)
    top_b, bot_b, left_b, right_b = _unmapped_strips(valid_b)

    return RansacAlignment(
        success=True,
        detector=detector_name,
        inliers=n_inliers,
        total_matches=n_good,
        inlier_bbox_coverage=bbox_cov,
        scale=scale,
        rotation_deg=rotation_deg,
        overlap_a=overlap_a,
        overlap_b=overlap_b,
        unmapped_top_a=top_a,
        unmapped_bottom_a=bot_a,
        unmapped_top_b=top_b,
        unmapped_bottom_b=bot_b,
        unmapped_left_a=left_a,
        unmapped_right_a=right_a,
        unmapped_left_b=left_b,
        unmapped_right_b=right_b,
        matrix=matrix,
        warped_b=warped_b,
        valid_mask=valid_mask,
        min_keypoints=min_kps,
    )


def align_pair_ransac(
    rgb_a: np.ndarray | None,
    rgb_b: np.ndarray | None,
    *,
    prefer_sift: bool = False,
    allow_rotation: bool = False,
    allow_akaze_fallback: bool = True,
    gray_a: np.ndarray | None = None,
    gray_b: np.ndarray | None = None,
    id_a: int | None = None,
    id_b: int | None = None,
    path_a: str | Path | None = None,
    path_b: str | Path | None = None,
    verifier_cache: CPUVerifierCache | None = None,
) -> RansacAlignment:
    """Align image B onto image A using adaptive keypoint matching + RANSAC."""
    can_lazy_a = verifier_cache is not None and id_a is not None and path_a is not None
    can_lazy_b = verifier_cache is not None and id_b is not None and path_b is not None
    ga = gray_a if (gray_a is not None or can_lazy_a) else cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY)  # type: ignore[arg-type]
    gb = gray_b if (gray_b is not None or can_lazy_b) else cv2.cvtColor(rgb_b, cv2.COLOR_RGB2GRAY)  # type: ignore[arg-type]

    if prefer_sift:
        res = _run_detector_ransac(
            ga,
            gb,
            rgb_b,
            detector_name="sift",
            allow_rotation=allow_rotation,
            id_a=id_a,
            id_b=id_b,
            path_a=path_a,
            path_b=path_b,
            verifier_cache=verifier_cache,
        )
        if res.success and res.inliers >= 14:
            return res
        # Skip redundant AKAZE fallback on bulk weak candidates when SIFT already found
        # plenty of keypoints on both images yet matched virtually nothing.
        need_akaze = (
            allow_akaze_fallback
            or res.min_keypoints < 120
            or res.total_matches >= 8
            or res.inliers >= 6
        )
        if not need_akaze:
            return res
        alt = _run_detector_ransac(
            ga,
            gb,
            rgb_b,
            detector_name="akaze",
            allow_rotation=allow_rotation,
            id_a=id_a,
            id_b=id_b,
            path_a=path_a,
            path_b=path_b,
            verifier_cache=verifier_cache,
        )
        return alt if (alt.success and alt.inliers > res.inliers) else res

    res = _run_detector_ransac(
        ga,
        gb,
        rgb_b,
        detector_name="orb",
        allow_rotation=allow_rotation,
        id_a=id_a,
        id_b=id_b,
        path_a=path_a,
        path_b=path_b,
        verifier_cache=verifier_cache,
    )
    if res.success and res.inliers >= 22 and res.inlier_bbox_coverage >= 0.10:
        return res

    # Fallback to SIFT for harder edits / line-art / low-contrast pairs
    sift_res = _run_detector_ransac(
        ga,
        gb,
        rgb_b,
        detector_name="sift",
        allow_rotation=allow_rotation,
        id_a=id_a,
        id_b=id_b,
        path_a=path_a,
        path_b=path_b,
        verifier_cache=verifier_cache,
    )
    if sift_res.success and (not res.success or sift_res.inliers >= res.inliers):
        return sift_res
    return res


def _strip_has_text_bar(
    rgb: np.ndarray,
    top_frac: float,
    bottom_frac: float,
    side_unmapped: float = 0.0,
) -> bool:
    """Check if an unmapped top/bottom strip looks like a solid-background caption bar."""
    # Meme caption bars are added full-width; significant horizontal cropping indicates a 2D crop
    if side_unmapped >= 0.04:
        return False
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for frac, is_top in ((top_frac, True), (bottom_frac, False)):
        if frac < 0.06 or frac > 0.50:
            continue
        px = int(round(h * frac))
        strip = gray[:px, :] if is_top else gray[h - px :, :]
        if strip.size == 0:
            continue
        white_frac = float((strip >= 225).mean())
        black_frac = float((strip <= 30).mean())
        if white_frac >= 0.60:
            ink_frac = float((strip <= 120).mean())
            if 0.015 <= ink_frac <= 0.38:
                return True
        elif black_frac >= 0.60:
            ink_frac = float((strip >= 135).mean())
            if 0.015 <= ink_frac <= 0.38:
                return True
    return False


def _classify_verified_match(
    stats: PatchComparisonStats,
    *,
    rec_a: ImageRecord,
    rec_b: ImageRecord,
    caption_bar_diff: bool,
    unmapped_strip_ratio: float,
    is_manga: bool,
    min_overlap: float = 1.0,
) -> tuple[MatchType, float]:
    """Classify a verified match as REENCODED, EDITED_TEXT, or SIMILAR_VARIANT."""
    # Base confidence from robust patch similarity
    conf = min(
        0.99,
        max(
            0.0,
            0.55 * stats.textured_match_ratio
            + 0.30 * max(0.0, stats.median_sim)
            + 0.15 * max(0.0, stats.p75_sim),
        ),
    )

    # 1. Explicit caption bar difference (e.g., meme header added/changed)
    if caption_bar_diff:
        return MatchType.EDITED_TEXT, max(conf, 0.85)

    # 2. Significant localized edits on a very strongly matching background -> EDITED_TEXT
    # Note: small realistic text edits often cover < 5% of pixels (where p95_diff stays near 0),
    # so we also detect compact high-contrast sharp-edged diff clusters.
    has_sharp_localized_edit = (
        stats.changed_pixel_count >= 25
        and stats.changed_pixel_frac >= 0.0005
        and stats.changed_peak_diff >= 45.0
        and stats.diff_edge_density >= 0.20
        and (stats.changed_bbox_frac <= 0.35 or stats.changed_pixel_frac >= 0.006)
    )
    has_localized_edits = (
        has_sharp_localized_edit
        or (
            stats.changed_patch_count >= 2
            and stats.changed_patch_ratio >= 0.025
            and (stats.p95_diff >= 30.0 or stats.changed_peak_diff >= 65.0)
        )
        or (
            stats.changed_pixel_frac >= 0.012
            and (stats.p95_diff >= 35.0 or stats.changed_peak_diff >= 65.0)
        )
        or (
            stats.changed_patch_count >= 3
            and stats.diff_edge_density >= 0.08
            and stats.changed_pixel_frac >= 0.006
        )
    )

    if has_localized_edits:
        # Distinguish focused text/overlay edits (majority of textured patches intact)
        # from broad re-composition/heavy edits
        if stats.textured_match_ratio >= 0.45 and stats.p75_sim >= 0.84:
            return MatchType.EDITED_TEXT, min(0.98, max(conf, 0.78))
        return MatchType.SIMILAR_VARIANT, conf

    # 3. Clean visual match with no localized edits -> REENCODED (or cropped variant)
    if unmapped_strip_ratio >= 0.12 or min_overlap <= 0.88:
        # Notably cropped (vertically, horizontally, or overall area) without a caption bar
        return MatchType.SIMILAR_VARIANT, conf

    if stats.textured_match_ratio >= (0.86 if is_manga else 0.90) and stats.changed_pixel_frac < 0.015:
        return MatchType.REENCODED, min(0.99, max(conf, 0.90))

    return MatchType.EDITED_TEXT if stats.changed_patch_count >= 2 else MatchType.REENCODED, conf


def verify_pair_cpu(
    rec_a: ImageRecord,
    rec_b: ImageRecord,
    candidate: CandidatePair,
    *,
    scan_profile: ScanProfile = ScanProfile.AUTO,
    allow_rotation: bool = False,
    image_cache: dict[int, np.ndarray] | None = None,
    verifier_cache: CPUVerifierCache | None = None,
) -> VerificationResult:
    """Verify a candidate image pair using multi-path CPU verification.

    Path A: Fast direct robust patch comparison (when aspect ratios align closely).
    Path B: Local keypoint matching (ORB/SIFT/AKAZE) + RANSAC alignment + overlap patch check.
    """
    assert rec_a.id is not None and rec_b.id is not None

    rgb_a: np.ndarray | None = None
    rgb_b: np.ndarray | None = None
    gray_a: np.ndarray | None = None
    gray_b: np.ndarray | None = None

    def _load_error(exc: Exception) -> VerificationResult:
        return VerificationResult(
            id_a=rec_a.id,  # type: ignore[arg-type]
            id_b=rec_b.id,  # type: ignore[arg-type]
            is_match=False,
            ambiguous=False,
            verification_path="cpu_load_error",
            details={"error": str(exc)},
        )

    def _get_legacy_rgb(rec: ImageRecord) -> np.ndarray:
        assert rec.id is not None
        if image_cache is not None and rec.id in image_cache:
            return image_cache[rec.id]
        rgb, _, _, _ = load_image_rgb(rec.path, max_dim=640)
        if image_cache is not None:
            # Keep memory bounded for legacy plain-dict callers
            if len(image_cache) > 256:
                image_cache.clear()
            image_cache[rec.id] = rgb
        return rgb

    if verifier_cache is None:
        try:
            rgb_a = _get_legacy_rgb(rec_a)
            rgb_b = _get_legacy_rgb(rec_b)
        except Exception as exc:
            return _load_error(exc)

    is_manga = (
        scan_profile == ScanProfile.MANGA
        or rec_a.profile == ImageProfile.MANGA
        or rec_b.profile == ImageProfile.MANGA
        or (rec_a.is_monochrome and rec_b.is_monochrome)
    )

    ar_diff = abs(math.log(max(rec_a.aspect_ratio, 1e-3) / max(rec_b.aspect_ratio, 1e-3)))
    has_bar_either = rec_a.has_caption_bar or rec_b.has_caption_bar

    # ------------------------------------------------------------------
    # Path A: Direct aligned robust patch comparison (fast path)
    # ------------------------------------------------------------------
    direct_stats: PatchComparisonStats | None = None
    if ar_diff < 0.08:
        if verifier_cache is not None:
            try:
                patch_a = verifier_cache.get_patch_image(rec_a.id, rec_a.path, max_dim=640)
                patch_b = verifier_cache.get_patch_image(rec_b.id, rec_b.path, max_dim=640)
            except Exception as exc:
                return _load_error(exc)
        else:
            assert rgb_a is not None and rgb_b is not None
            patch_a, patch_b = rgb_a, rgb_b

        direct_stats = compare_aligned_patches(
            patch_a, patch_b, is_manga=is_manga, compute_pixel_diff=False
        )

        min_tex_patches = 10
        strong_direct = (
            direct_stats.n_textured_patches >= min_tex_patches
            and direct_stats.textured_match_ratio >= (0.58 if is_manga else 0.62)
            and direct_stats.median_sim >= (0.80 if is_manga else 0.84)
            and direct_stats.p75_sim >= 0.88
            and (is_manga or direct_stats.mean_color_diff <= 0.14)
        )

        if strong_direct:
            # Compute pixel diff + Canny edge stats only for verified direct matches
            direct_stats = compare_aligned_patches(
                patch_a, patch_b, is_manga=is_manga, compute_pixel_diff=True
            )
            # Check whether caption bars differ if both have caption bars of same height
            bar_diff = False
            if has_bar_either and (
                rec_a.has_caption_bar != rec_b.has_caption_bar
                or (
                    direct_stats.changed_patch_count >= 2
                    and (rec_a.caption_bar_top > 0 or rec_a.caption_bar_bottom > 0)
                )
            ):
                bar_diff = True

            match_type, conf = _classify_verified_match(
                direct_stats,
                rec_a=rec_a,
                rec_b=rec_b,
                caption_bar_diff=bar_diff,
                unmapped_strip_ratio=0.0,
                is_manga=is_manga,
            )
            return VerificationResult(
                id_a=rec_a.id,
                id_b=rec_b.id,
                is_match=True,
                ambiguous=False,
                match_type=match_type,
                confidence=round(conf, 4),
                verification_path="cpu_patch",
                details={
                    "candidate_reasons": candidate.reasons,
                    "textured_patches": direct_stats.n_textured_patches,
                    "textured_match_ratio": round(direct_stats.textured_match_ratio, 4),
                    "changed_patch_ratio": round(direct_stats.changed_patch_ratio, 4),
                    "median_sim": round(direct_stats.median_sim, 4),
                    "p75_sim": round(direct_stats.p75_sim, 4),
                    "changed_pixel_frac": round(direct_stats.changed_pixel_frac, 4),
                    "diff_edge_density": round(direct_stats.diff_edge_density, 4),
                    "is_manga": is_manga,
                },
            )

    # ------------------------------------------------------------------
    # Path B: Local Keypoint + RANSAC geometric alignment + patch check
    # ------------------------------------------------------------------
    strong_candidate = (
        (candidate.min_hamming is not None and candidate.min_hamming <= 8)
        or (candidate.dl_similarity is not None and candidate.dl_similarity >= 0.84)
        or candidate.source == "exhaustive"
    )
    try:
        ransac = align_pair_ransac(
            rgb_a,
            rgb_b,
            prefer_sift=is_manga or has_bar_either,
            allow_rotation=allow_rotation,
            allow_akaze_fallback=strong_candidate,
            gray_a=gray_a,
            gray_b=gray_b,
            id_a=rec_a.id,
            id_b=rec_b.id,
            path_a=rec_a.path,
            path_b=rec_b.path,
            verifier_cache=verifier_cache,
        )
    except Exception as exc:
        return _load_error(exc)

    if (
        ransac.success
        and ransac.warped_b is not None
        and ransac.valid_mask is not None
        and max(ransac.overlap_a, ransac.overlap_b) >= 0.40
        and min(ransac.overlap_a, ransac.overlap_b) >= 0.30
    ):
        if verifier_cache is not None:
            try:
                if rgb_a is None:
                    rgb_a, _ = verifier_cache.get_image(rec_a.id, rec_a.path, max_dim=640)
                if rgb_b is None:
                    rgb_b, _ = verifier_cache.get_image(rec_b.id, rec_b.path, max_dim=640)
            except Exception as exc:
                return _load_error(exc)
        assert rgb_a is not None and rgb_b is not None

        overlap_stats = compare_aligned_patches(
            rgb_a,
            ransac.warped_b,
            valid_mask=ransac.valid_mask,
            is_manga=is_manga,
            compute_pixel_diff=False,
        )

        unmapped_max = max(
            ransac.unmapped_top_a,
            ransac.unmapped_bottom_a,
            ransac.unmapped_top_b,
            ransac.unmapped_bottom_b,
            ransac.unmapped_left_a,
            ransac.unmapped_right_a,
            ransac.unmapped_left_b,
            ransac.unmapped_right_b,
        )
        side_unmapped_a = max(ransac.unmapped_left_a, ransac.unmapped_right_a)
        side_unmapped_b = max(ransac.unmapped_left_b, ransac.unmapped_right_b)
        min_overlap = min(ransac.overlap_a, ransac.overlap_b)
        caption_bar_diff = (
            _strip_has_text_bar(
                rgb_a, ransac.unmapped_top_a, ransac.unmapped_bottom_a, side_unmapped_a
            )
            or _strip_has_text_bar(
                rgb_b, ransac.unmapped_top_b, ransac.unmapped_bottom_b, side_unmapped_b
            )
            or (
                rec_a.has_caption_bar != rec_b.has_caption_bar
                and max(
                    ransac.unmapped_top_a,
                    ransac.unmapped_bottom_a,
                    ransac.unmapped_top_b,
                    ransac.unmapped_bottom_b,
                )
                >= 0.06
                and max(side_unmapped_a, side_unmapped_b) < 0.04
            )
        )

        strong_ransac = (
            overlap_stats.n_textured_patches >= 8
            and (
                (
                    overlap_stats.textured_match_ratio >= 0.50
                    and overlap_stats.median_sim >= 0.78
                    and overlap_stats.p75_sim >= 0.86
                )
                or (
                    ransac.inliers >= 28
                    and ransac.inlier_bbox_coverage >= 0.14
                    and overlap_stats.textured_match_ratio >= 0.42
                    and overlap_stats.p75_sim >= 0.84
                )
            )
            and (is_manga or overlap_stats.mean_color_diff <= 0.16)
        )

        if strong_ransac:
            overlap_stats = compare_aligned_patches(
                rgb_a,
                ransac.warped_b,
                valid_mask=ransac.valid_mask,
                is_manga=is_manga,
                compute_pixel_diff=True,
            )
            match_type, conf = _classify_verified_match(
                overlap_stats,
                rec_a=rec_a,
                rec_b=rec_b,
                caption_bar_diff=caption_bar_diff,
                unmapped_strip_ratio=unmapped_max,
                is_manga=is_manga,
                min_overlap=min_overlap,
            )
            # Boost confidence slightly when RANSAC has abundant well-spread inliers
            if ransac.inliers >= 30 and ransac.inlier_bbox_coverage >= 0.18:
                conf = min(0.99, max(conf, 0.86))

            return VerificationResult(
                id_a=rec_a.id,
                id_b=rec_b.id,
                is_match=True,
                ambiguous=False,
                match_type=match_type,
                confidence=round(conf, 4),
                verification_path=f"cpu_ransac_{ransac.detector}",
                details={
                    "candidate_reasons": candidate.reasons,
                    "detector": ransac.detector,
                    "inliers": ransac.inliers,
                    "total_matches": ransac.total_matches,
                    "inlier_bbox_coverage": round(ransac.inlier_bbox_coverage, 4),
                    "scale": round(ransac.scale, 3),
                    "rotation_deg": round(ransac.rotation_deg, 2),
                    "overlap_a": round(ransac.overlap_a, 3),
                    "overlap_b": round(ransac.overlap_b, 3),
                    "caption_bar_diff": caption_bar_diff,
                    "textured_patches": overlap_stats.n_textured_patches,
                    "textured_match_ratio": round(overlap_stats.textured_match_ratio, 4),
                    "changed_patch_ratio": round(overlap_stats.changed_patch_ratio, 4),
                    "median_sim": round(overlap_stats.median_sim, 4),
                    "p75_sim": round(overlap_stats.p75_sim, 4),
                    "changed_pixel_frac": round(overlap_stats.changed_pixel_frac, 4),
                    "is_manga": is_manga,
                },
            )

        # Borderline RANSAC + overlap -> mark ambiguous for optional DL escalation
        if (
            (ransac.inliers >= 12 and overlap_stats.p75_sim >= 0.72)
            or overlap_stats.textured_match_ratio >= 0.34
        ):
            return VerificationResult(
                id_a=rec_a.id,
                id_b=rec_b.id,
                is_match=False,
                ambiguous=True,
                confidence=round(max(0.0, overlap_stats.median_sim), 4),
                verification_path=f"cpu_ransac_{ransac.detector}_ambiguous",
                details={
                    "candidate_reasons": candidate.reasons,
                    "inliers": ransac.inliers,
                    "textured_match_ratio": round(overlap_stats.textured_match_ratio, 4),
                    "median_sim": round(overlap_stats.median_sim, 4),
                    "p75_sim": round(overlap_stats.p75_sim, 4),
                },
            )

    # Check if direct comparison was borderline / low-texture -> escalate to DL if available
    borderline_direct = False
    if direct_stats is not None:
        if (
            (direct_stats.textured_match_ratio >= 0.36 and direct_stats.p75_sim >= 0.74)
            or (
                direct_stats.n_textured_patches < 10
                and candidate.min_hamming is not None
                and candidate.min_hamming <= 8
            )
        ):
            borderline_direct = True
    elif (
        (
            (
                candidate.source == "dl_embedding"
                and (candidate.dl_similarity is None or candidate.dl_similarity >= 0.84)
            )
            or (candidate.min_hamming is not None and candidate.min_hamming <= 7)
        )
        and rec_a.entropy >= 1.0
        and rec_b.entropy >= 1.0
    ):
        borderline_direct = True

    details: dict[str, Any] = {
        "candidate_reasons": candidate.reasons,
        "ransac_inliers": ransac.inliers,
        "ar_diff": round(ar_diff, 3),
    }
    if direct_stats is not None:
        details.update(
            {
                "textured_patches": direct_stats.n_textured_patches,
                "textured_match_ratio": round(direct_stats.textured_match_ratio, 4),
                "median_sim": round(direct_stats.median_sim, 4),
                "p75_sim": round(direct_stats.p75_sim, 4),
            }
        )

    return VerificationResult(
        id_a=rec_a.id,
        id_b=rec_b.id,
        is_match=False,
        ambiguous=borderline_direct,
        confidence=round(direct_stats.median_sim, 4) if direct_stats else 0.0,
        verification_path="cpu_ambiguous" if borderline_direct else "cpu_rejected",
        details=details,
    )


def compute_pair_diff_masks(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    *,
    allow_rotation: bool = False,
    diff_threshold: float = 26.0,
    max_side: int = 384,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute aligned boolean changed-region masks `(mask_a, mask_b)` for an image pair.

    Each returned mask is a 2D boolean array aligned to its respective image's aspect/frame
    (at working resolution <= `max_side`), where True marks pixels that differ meaningfully
    (such as edited/translated speech bubbles or captions). Used for diff-aware OCR weighting.
    """
    ha, wa = rgb_a.shape[:2]
    hb, wb = rgb_b.shape[:2]

    def _downscale(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        scale = min(1.0, max_side / max(h, w, 1))
        if scale >= 1.0:
            return img
        nw = max(32, int(round(w * scale)))
        nh = max(32, int(round(h * scale)))
        return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

    a_small = _downscale(rgb_a)
    b_small = _downscale(rgb_b)
    sa_h, sa_w = a_small.shape[:2]
    sb_h, sb_w = b_small.shape[:2]

    # Try RANSAC similarity alignment first (handles crops, borders, aspect tweaks)
    ransac = align_pair_ransac(a_small, b_small, allow_rotation=allow_rotation)
    if (
        ransac.success
        and ransac.warped_b is not None
        and ransac.valid_mask is not None
        and ransac.matrix is not None
    ):
        blur_a = cv2.GaussianBlur(a_small, (3, 3), 0).astype(np.float32)
        blur_b = cv2.GaussianBlur(ransac.warped_b, (3, 3), 0).astype(np.float32)
        diff_map = np.abs(blur_a - blur_b).mean(axis=2)

        valid = ransac.valid_mask
        if not valid.all():
            padded = np.pad(valid.astype(np.uint8), 3, mode="constant", constant_values=1)
            eroded = cv2.erode(padded, np.ones((7, 7), dtype=np.uint8))[3:-3, 3:-3] > 0
            if eroded.any():
                valid = eroded

        changed_a_u8 = ((valid & (diff_map > diff_threshold)).astype(np.uint8)) * 255
        # Dilate slightly so thin glyph strokes inside changed speech bubbles overlap boxes
        kernel = np.ones((7, 7), dtype=np.uint8)
        changed_a_u8 = cv2.dilate(changed_a_u8, kernel, iterations=1)

        inv_m = cv2.invertAffineTransform(ransac.matrix)
        changed_b_u8 = cv2.warpAffine(
            changed_a_u8,
            inv_m,
            (sb_w, sb_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return changed_a_u8 > 0, changed_b_u8 > 0

    # Direct resized fallback when aspect ratios match closely or RANSAC had few keypoints
    b_resized = cv2.resize(b_small, (sa_w, sa_h), interpolation=cv2.INTER_AREA)
    blur_a = cv2.GaussianBlur(a_small, (3, 3), 0).astype(np.float32)
    blur_b = cv2.GaussianBlur(b_resized, (3, 3), 0).astype(np.float32)
    diff_map = np.abs(blur_a - blur_b).mean(axis=2)
    changed_a_u8 = ((diff_map > diff_threshold).astype(np.uint8)) * 255
    kernel = np.ones((7, 7), dtype=np.uint8)
    changed_a_u8 = cv2.dilate(changed_a_u8, kernel, iterations=1)
    changed_b_u8 = cv2.resize(changed_a_u8, (sb_w, sb_h), interpolation=cv2.INTER_NEAREST)
    return changed_a_u8 > 0, changed_b_u8 > 0
