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


class CPUVerifierCache:
    """Thread-safe bounded LRU cache for decoded RGB/gray images and local keypoints."""

    def __init__(self, *, max_images: int = 512, max_keypoints: int = 1024) -> None:
        self._max_images = max(16, int(max_images))
        self._max_keypoints = max(32, int(max_keypoints))
        self._lock = threading.Lock()
        self._images: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._keypoints: OrderedDict[tuple[int, str], tuple[np.ndarray, np.ndarray | None]] = OrderedDict()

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
        entry = (rgb, gray)

        with self._lock:
            existing = self._images.get(image_id)
            if existing is not None:
                self._images.move_to_end(image_id)
                return existing
            self._images[image_id] = entry
            while len(self._images) > self._max_images:
                self._images.popitem(last=False)
        return entry

    def get_keypoints(
        self,
        image_id: int,
        gray: np.ndarray,
        detector_name: str,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        key = (image_id, detector_name)
        with self._lock:
            cached = self._keypoints.get(key)
            if cached is not None:
                self._keypoints.move_to_end(key)
                return cached

        # Run OpenCV detector outside the lock (GIL-released C++ work)
        entry = _extract_keypoints(gray, detector_name)

        with self._lock:
            existing = self._keypoints.get(key)
            if existing is not None:
                self._keypoints.move_to_end(key)
                return existing
            self._keypoints[key] = entry
            while len(self._keypoints) > self._max_keypoints:
                self._keypoints.popitem(last=False)
        return entry

    def clear(self) -> None:
        with self._lock:
            self._images.clear()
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
            m_work = (
                cv2.resize(
                    valid_mask.astype(np.uint8),
                    (nw, nh),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )
        else:
            m_work = np.ones((nh, nw), dtype=bool)
    else:
        a_work = rgb_a
        b_work = rgb_b
        m_work = (
            valid_mask.astype(bool)
            if valid_mask is not None
            else np.ones((h, w), dtype=bool)
        )

    nh, nw = a_work.shape[:2]
    gray_a = cv2.cvtColor(a_work, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray_b = cv2.cvtColor(b_work, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Light Gaussian blur for pixel diff map to suppress 1px resize/JPEG ringing
    blur_a = cv2.GaussianBlur(a_work, (3, 3), 0).astype(np.float32)
    blur_b = cv2.GaussianBlur(b_work, (3, 3), 0).astype(np.float32)
    diff_map = np.abs(blur_a - blur_b).mean(axis=2)

    # Edge map for checking if differing regions contain sharp text strokes
    edges_a = cv2.Canny(gray_a.astype(np.uint8), 60, 160) > 0
    edges_b = cv2.Canny(gray_b.astype(np.uint8), 60, 160) > 0
    edges_union = edges_a | edges_b

    # Erode interior warp-boundary pixels of valid_mask so cv2.warpAffine's black
    # border cannot bleed through the 3x3 Gaussian blur / Canny edges into diff stats.
    if not m_work.all():
        padded_mask = np.pad(m_work.astype(np.uint8), 3, mode="constant", constant_values=1)
        diff_mask = cv2.erode(padded_mask, np.ones((7, 7), dtype=np.uint8))[3:-3, 3:-3] > 0
        if not diff_mask.any():
            diff_mask = m_work
    else:
        diff_mask = m_work

    valid_diffs = diff_map[diff_mask]
    if valid_diffs.size > 0:
        changed_px_mask = diff_mask & (diff_map > 28.0)
        changed_pixel_count = int(changed_px_mask.sum())
        changed_pixel_frac = float(changed_pixel_count) / float(valid_diffs.size)
        p95_diff = float(np.percentile(valid_diffs, 95))
        changed_peak_diff = float(valid_diffs.max())
        if changed_pixel_count > 0:
            diff_edge_density = float(edges_union[changed_px_mask].mean())
            cy, cx = np.nonzero(changed_px_mask)
            bbox_area = float((int(cy.max()) - int(cy.min()) + 1) * (int(cx.max()) - int(cx.min()) + 1))
            changed_bbox_frac = bbox_area / float(max(valid_diffs.size, 1))
        else:
            diff_edge_density = 0.0
            changed_bbox_frac = 0.0
    else:
        changed_pixel_count = 0
        changed_pixel_frac = 1.0
        p95_diff = 255.0
        changed_peak_diff = 255.0
        diff_edge_density = 0.0
        changed_bbox_frac = 0.0

    # Grid evaluation
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    ys = np.linspace(0, nh, grid + 1, dtype=int)
    xs = np.linspace(0, nw, grid + 1, dtype=int)

    n_valid = 0
    textured_sims: list[float] = []
    matching_color_diffs: list[float] = []

    match_th = 0.78 if is_manga else 0.82
    high_th = 0.91 if is_manga else 0.93
    changed_th = 0.70

    for r in range(grid):
        y0, y1 = int(ys[r]), int(ys[r + 1])
        if y1 - y0 < 4:
            continue
        for c in range(grid):
            x0, x1 = int(xs[c]), int(xs[c + 1])
            if x1 - x0 < 4:
                continue

            pm = m_work[y0:y1, x0:x1]
            if float(pm.mean()) < 0.60:
                continue
            n_valid += 1

            pa = gray_a[y0:y1, x0:x1][pm]
            pb = gray_b[y0:y1, x0:x1][pm]

            std_a = float(pa.std())
            std_b = float(pb.std())
            # Ignore mutually flat patches (e.g., blank white/black background)
            if max(std_a, std_b) < 9.5:
                continue

            mu_a = float(pa.mean())
            mu_b = float(pb.mean())
            var_a = std_a * std_a
            var_b = std_b * std_b
            cov = float(((pa - mu_a) * (pb - mu_b)).mean())

            ssim = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / (
                (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
            )
            ncc = cov / (std_a * std_b + 1e-4)

            # Weight NCC higher for manga/monochrome to tolerate scan contrast shifts
            sim = (0.35 * ssim + 0.65 * ncc) if is_manga else (0.50 * ssim + 0.50 * ncc)

            # For color images, penalize large chromatic shift even if luminance correlates
            rgb_diff_norm = float(
                np.abs(
                    a_work[y0:y1, x0:x1][pm].astype(np.float32)
                    - b_work[y0:y1, x0:x1][pm].astype(np.float32)
                ).mean()
            ) / 255.0
            if not is_manga and rgb_diff_norm > 0.16:
                sim -= min(0.45, (rgb_diff_norm - 0.16) * 1.5)

            sim = max(-1.0, min(1.0, sim))
            textured_sims.append(sim)
            if sim >= match_th:
                matching_color_diffs.append(rgb_diff_norm)

    n_tex = len(textured_sims)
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

    arr = np.array(textured_sims, dtype=np.float32)
    match_ratio = float((arr >= match_th).mean())
    high_ratio = float((arr >= high_th).mean())
    changed_mask = arr < changed_th
    changed_count = int(changed_mask.sum())
    changed_ratio = float(changed_mask.mean())
    median_sim = float(np.median(arr))
    p75_sim = float(np.percentile(arr, 75))
    mean_col = float(np.median(matching_color_diffs)) if matching_color_diffs else 1.0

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
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    rgb_b: np.ndarray,
    *,
    detector_name: str,
    allow_rotation: bool = False,
    id_a: int | None = None,
    id_b: int | None = None,
    verifier_cache: CPUVerifierCache | None = None,
) -> RansacAlignment:
    ha, wa = gray_a.shape[:2]
    hb, wb = gray_b.shape[:2]

    if detector_name == "sift":
        norm = cv2.NORM_L2
        ratio = 0.75
    elif detector_name == "akaze":
        norm = cv2.NORM_HAMMING
        ratio = 0.78
    else:
        norm = cv2.NORM_HAMMING
        ratio = 0.76

    if verifier_cache is not None and id_a is not None:
        pts_a_all, des_a = verifier_cache.get_keypoints(id_a, gray_a, detector_name)
    else:
        pts_a_all, des_a = _extract_keypoints(gray_a, detector_name)

    if verifier_cache is not None and id_b is not None:
        pts_b_all, des_b = verifier_cache.get_keypoints(id_b, gray_b, detector_name)
    else:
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

    matcher = cv2.BFMatcher(norm, crossCheck=False)
    knn = matcher.knnMatch(des_b, des_a, k=2)

    q_indices: list[int] = []
    t_indices: list[int] = []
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
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    *,
    prefer_sift: bool = False,
    allow_rotation: bool = False,
    allow_akaze_fallback: bool = True,
    gray_a: np.ndarray | None = None,
    gray_b: np.ndarray | None = None,
    id_a: int | None = None,
    id_b: int | None = None,
    verifier_cache: CPUVerifierCache | None = None,
) -> RansacAlignment:
    """Align image B onto image A using adaptive keypoint matching + RANSAC."""
    ga = gray_a if gray_a is not None else cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY)
    gb = gray_b if gray_b is not None else cv2.cvtColor(rgb_b, cv2.COLOR_RGB2GRAY)

    if prefer_sift:
        res = _run_detector_ransac(
            ga,
            gb,
            rgb_b,
            detector_name="sift",
            allow_rotation=allow_rotation,
            id_a=id_a,
            id_b=id_b,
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

    def _get_rgb_gray(rec: ImageRecord) -> tuple[np.ndarray, np.ndarray | None]:
        assert rec.id is not None
        if verifier_cache is not None:
            return verifier_cache.get_image(rec.id, rec.path, max_dim=640)
        if image_cache is not None and rec.id in image_cache:
            return image_cache[rec.id], None
        rgb, _, _, _ = load_image_rgb(rec.path, max_dim=640)
        if image_cache is not None:
            # Keep memory bounded for legacy plain-dict callers
            if len(image_cache) > 256:
                image_cache.clear()
            image_cache[rec.id] = rgb
        return rgb, None

    try:
        rgb_a, gray_a = _get_rgb_gray(rec_a)
        rgb_b, gray_b = _get_rgb_gray(rec_b)
    except Exception as exc:
        return VerificationResult(
            id_a=rec_a.id,
            id_b=rec_b.id,
            is_match=False,
            ambiguous=False,
            verification_path="cpu_load_error",
            details={"error": str(exc)},
        )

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
        direct_stats = compare_aligned_patches(rgb_a, rgb_b, is_manga=is_manga)

        min_tex_patches = 10
        strong_direct = (
            direct_stats.n_textured_patches >= min_tex_patches
            and direct_stats.textured_match_ratio >= (0.58 if is_manga else 0.62)
            and direct_stats.median_sim >= (0.80 if is_manga else 0.84)
            and direct_stats.p75_sim >= 0.88
            and (is_manga or direct_stats.mean_color_diff <= 0.14)
        )

        if strong_direct:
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
        verifier_cache=verifier_cache,
    )

    if (
        ransac.success
        and ransac.warped_b is not None
        and ransac.valid_mask is not None
        and max(ransac.overlap_a, ransac.overlap_b) >= 0.40
        and min(ransac.overlap_a, ransac.overlap_b) >= 0.30
    ):
        overlap_stats = compare_aligned_patches(
            rgb_a,
            ransac.warped_b,
            valid_mask=ransac.valid_mask,
            is_manga=is_manga,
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
