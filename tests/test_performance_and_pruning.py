"""Regression tests for candidate top-K pruning, hub suppression, and parallel CPU verification."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from imgdedup.candidates import (
    find_dl_candidates,
    find_perceptual_candidates,
    prune_perceptual_candidates_with_dl,
)
from imgdedup.db import DedupDB
from imgdedup.models import (
    CandidatePair,
    DLMode,
    ImageProfile,
    ImageRecord,
    OCRMode,
    ScanProfile,
)
from imgdedup.pipeline import run_scan
from imgdedup.verify_cpu import CPUVerifierCache, verify_pair_cpu


def test_find_dl_candidates_symmetric_top_k_and_high_sim_unlimited() -> None:
    rng = np.random.default_rng(7)
    n = 60
    ids = list(range(1, n + 1))

    # Build 60 "same-artist manga" vectors around one shared base direction so all pairs have ~0.82 cos
    base = np.zeros(64, dtype=np.float32)
    base[0] = 1.0
    noise = rng.normal(0.0, 1.0, size=(n, 64)).astype(np.float32)
    noise[:, 0] = 0.0
    noise /= np.maximum(np.linalg.norm(noise, axis=1, keepdims=True), 1e-8)
    # cos(a, b) ~= alpha^2; alpha=0.91 -> pairwise cos ~= 0.828
    emb = 0.91 * base[None, :] + float(np.sqrt(1.0 - 0.91**2)) * noise
    # Inject a true duplicate pair at the extreme opposite ends (id=1 and id=60)
    emb[59] = emb[0].copy()

    cands_capped = find_dl_candidates(
        ids, emb, cosine_threshold=0.78, top_k=5, high_sim_unlimited=0.92
    )
    cands_uncapped = find_dl_candidates(
        ids, emb, cosine_threshold=0.78, top_k=None
    )

    # Uncapped emits almost all 1,770 pairs; top_k=5 dramatically caps the dense clique
    assert len(cands_uncapped) > 1200
    assert len(cands_capped) <= n * 5
    keys = {(c.id_a, c.id_b) for c in cands_capped}
    # Opposite-end duplicate (1, 60) must always be found symmetrically
    assert (1, 60) in keys

    # Large cluster of 20 near-identical vectors (>= high_sim_unlimited=0.92) must NOT be truncated by top_k=5
    ident_ids = list(range(1, 21))
    ident_emb = np.tile(base, (20, 1))
    ident_cands = find_dl_candidates(
        ident_ids, ident_emb, cosine_threshold=0.78, top_k=5, high_sim_unlimited=0.92
    )
    assert len(ident_cands) == 20 * 19 // 2


def test_find_perceptual_candidates_hub_suppression_and_strong_retention() -> None:
    def _rec(img_id: int, *, dh: int, ph: int) -> ImageRecord:
        return ImageRecord(
            id=img_id,
            path=f"/fake/{img_id}.png",
            file_size=1000,
            mtime_ns=1,
            width=800,
            height=1200,
            img_format="PNG",
            profile=ImageProfile.MANGA,
            phash_full=ph,
            dhash_full=dh,
            phash_body=ph,
            phash_center=ph,
            phash_edge=ph,
        )

    # Hub image (id=1) collides weakly on ONLY dhash (Hamming=11) with 90 unrelated leaf images
    # whose other hashes are completely different (high Hamming)
    rng = np.random.default_rng(123)
    hub_dh = 0
    # 11-bit mask for weak single-view dhash collision
    weak_dh_mask = (1 << 11) - 1
    records = [_rec(1, dh=hub_dh, ph=0)]
    for i in range(2, 92):
        # Distinct phash far from 0 (32+ bits set) so ONLY dhash matches weakly at distance 11
        rand_bits = int(rng.integers(0, 1 << 63, dtype=np.uint64)) | 0xAAAAAAAA55555555
        # Make sure ph is far from 0 and far from other leaves
        ph_val = rand_bits ^ ((i * 0x9E3779B97F4A7C15) & ((1 << 64) - 1))
        # Vary which 11 bits are set slightly so leaves are far from each other on dhash too
        dh_val = weak_dh_mask if i < 20 else ((1 << 11) - 1) << ((i % 45) + 1)
        records.append(_rec(i, dh=dh_val & ((1 << 64) - 1), ph=ph_val & ((1 << 64) - 1)))

    # Add a true strong duplicate of the hub (id=99, Hamming=2 on all views)
    records.append(_rec(99, dh=0b11, ph=0b11))

    cands = find_perceptual_candidates(
        records,
        scan_profile=ScanProfile.MANGA,
        max_weak_per_image=10,
        strong_hamming_cap=8,
    )
    hub_edges = [c for c in cands if c.id_a == 1 or c.id_b == 1]
    # Strong duplicate (1, 99) is guaranteed retained
    assert any({c.id_a, c.id_b} == {1, 99} for c in hub_edges)
    # Hub suppression prevented all 90 weak leaves from pulling the hub back in
    weak_hub_edges = [c for c in hub_edges if c.min_hamming is not None and c.min_hamming > 8 and len(c.reasons) == 1]
    assert len(weak_hub_edges) <= 10


def test_prune_perceptual_candidates_with_dl_keeps_real_and_tight_drops_collisions() -> None:
    e_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e_dup = np.array([0.92, 0.39, 0.0, 0.0], dtype=np.float32)  # cos ~ 0.92
    e_other = np.array([0.20, 0.0, 0.98, 0.0], dtype=np.float32)  # cos ~ 0.20
    embs = {1: e_a, 2: e_dup, 3: e_other, 4: e_other}

    cand_map = {
        (1, 2): CandidatePair(1, 2, source="perceptual", min_hamming=14, reasons=["phash=14"]),
        (1, 3): CandidatePair(1, 3, source="perceptual", min_hamming=12, reasons=["edge_phash=12"]),
        # Tight hash safety net (min_hamming=5 <= 6) survives even with low DL cosine
        (1, 4): CandidatePair(1, 4, source="perceptual", min_hamming=5, reasons=["phash=5"]),
    }

    pruned = prune_perceptual_candidates_with_dl(
        cand_map, embs, min_cosine=0.55, keep_tight_hamming=6
    )
    assert pruned == 1
    assert (1, 2) in cand_map
    assert cand_map[(1, 2)].dl_similarity is not None and cand_map[(1, 2)].dl_similarity > 0.90
    assert (1, 3) not in cand_map
    assert (1, 4) in cand_map


def test_cpu_verifier_cache_thread_safe_dedups_keypoint_extraction_and_parallel_scan(
    tmp_path: Path, monkeypatch
) -> None:
    # Build 6 distinct textured manga-style images + 1 edited duplicate of image 0
    rng = np.random.default_rng(99)
    paths: list[Path] = []
    for i in range(6):
        arr = np.full((320, 240, 3), 240, dtype=np.uint8)
        pil = Image.fromarray(arr)
        dr = ImageDraw.Draw(pil)
        for _ in range(35):
            x0, y0 = int(rng.integers(10, 200)), int(rng.integers(10, 280))
            x1, y1 = x0 + int(rng.integers(15, 45)), y0 + int(rng.integers(15, 45))
            dr.rectangle([x0, y0, x1, y1], outline=(20, 20, 20), width=2)
        p = tmp_path / f"img_{i}.png"
        pil.save(p)
        paths.append(p)

    # Create an edited copy of img_0 with a shifted text box
    dup_pil = Image.open(paths[0]).convert("RGB")
    dr = ImageDraw.Draw(dup_pil)
    dr.rectangle([70, 120, 170, 180], fill=(255, 255, 255), outline=(0, 0, 0), width=3)
    dr.line([(80, 150), (160, 150)], fill=(10, 10, 10), width=4)
    p_dup = tmp_path / "img_0_edit.png"
    dup_pil.save(p_dup)
    paths.append(p_dup)

    import imgdedup.verify_cpu as vc_mod

    orig_extract = vc_mod._extract_keypoints
    extract_calls: list[tuple[tuple[int, int], str]] = []

    def _counting_extract(gray: np.ndarray, det: str):
        extract_calls.append((gray.shape, det))
        return orig_extract(gray, det)

    monkeypatch.setattr(vc_mod, "_extract_keypoints", _counting_extract)

    recs = [
        ImageRecord(
            id=idx + 1,
            path=str(p),
            file_size=p.stat().st_size,
            mtime_ns=p.stat().st_mtime_ns,
            width=240,
            height=320,
            img_format="PNG",
            profile=ImageProfile.MANGA,
        )
        for idx, p in enumerate(paths)
    ]

    vcache = CPUVerifierCache(max_images=64, max_keypoints=128)
    # Run all 21 pairs concurrently across 4 threads sharing vcache
    pairs = [(recs[i], recs[j]) for i in range(len(recs)) for j in range(i + 1, len(recs))]

    def _run_one(pair: tuple[ImageRecord, ImageRecord]):
        ra, rb = pair
        assert ra.id is not None and rb.id is not None
        cand = CandidatePair(ra.id, rb.id, source="perceptual", min_hamming=12, reasons=["phash=12"])
        return verify_pair_cpu(
            ra, rb, cand, scan_profile=ScanProfile.MANGA, verifier_cache=vcache
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run_one, pairs))

    # The edited pair (img_0, img_0_edit) must be matched accurately; unrelated pairs rejected
    matched = {(r.id_a, r.id_b) for r in results if r.is_match}
    assert (1, 7) in matched
    assert len(matched) == 1

    # Cached images & keypoints must be frozen read-only
    rgb0, gray0 = vcache.get_image(1, paths[0])
    assert rgb0.flags.writeable is False
    assert gray0.flags.writeable is False

    # Because keypoints are cached per image ID, SIFT was extracted far fewer times than 2 * 21 = 42
    sift_calls = [c for c in extract_calls if c[1] == "sift"]
    assert len(sift_calls) <= len(recs) * 2  # at most minor first-touch race across 4 threads

    # Parallel vs sequential run_scan produces identical groups
    monkeypatch.setattr(vc_mod, "_extract_keypoints", orig_extract)
    db1 = tmp_path / "seq.db"
    db4 = tmp_path / "par.db"
    with DedupDB(db1) as s1:
        run_scan([tmp_path], s1, dl_mode=DLMode.OFF, ocr_mode=OCRMode.OFF, exhaustive=True, workers=1, scan_profile=ScanProfile.MANGA)
        g1 = [(g.primary_match_type, sorted(m.image.path for m in g.members)) for g in s1.get_groups()]
    with DedupDB(db4) as s4:
        run_scan([tmp_path], s4, dl_mode=DLMode.OFF, ocr_mode=OCRMode.OFF, exhaustive=True, workers=4, scan_profile=ScanProfile.MANGA)
        g4 = [(g.primary_match_type, sorted(m.image.path for m in g.members)) for g in s4.get_groups()]
    assert g1 == g4
    assert len(g1) == 1


def test_vectorized_compare_aligned_patches_matches_naive_reference() -> None:
    import cv2
    from imgdedup.verify_cpu import compare_aligned_patches

    rng = np.random.default_rng(2026)
    # Use non-multiple-of-12 dimensions to exercise uneven cell boundaries
    h, w = 317, 251
    img_a = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    # Create an edited/noisy copy with a flat region and a modified patch
    img_b = img_a.copy()
    img_a[:60, :80] = 245
    img_b[:60, :80] = 245
    img_b[100:160, 80:150] = rng.integers(0, 256, size=(60, 70, 3), dtype=np.uint8)
    mask = np.ones((h, w), dtype=bool)
    mask[:35, :] = False
    mask[:, -25:] = False

    def _naive_grid(a: np.ndarray, b: np.ndarray, m: np.ndarray | None, is_manga: bool):
        ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
        mm = m if m is not None else np.ones(ga.shape, dtype=bool)
        c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
        ys = np.linspace(0, h, 13, dtype=int)
        xs = np.linspace(0, w, 13, dtype=int)
        match_th = 0.78 if is_manga else 0.82
        n_valid = 0
        sims, cols = [], []
        for r in range(12):
            y0, y1 = int(ys[r]), int(ys[r + 1])
            for c in range(12):
                x0, x1 = int(xs[c]), int(xs[c + 1])
                pm = mm[y0:y1, x0:x1]
                if float(pm.mean()) < 0.60:
                    continue
                n_valid += 1
                pa, pb = ga[y0:y1, x0:x1][pm], gb[y0:y1, x0:x1][pm]
                sa, sb = float(pa.std()), float(pb.std())
                if max(sa, sb) < 9.5:
                    continue
                ma, mb = float(pa.mean()), float(pb.mean())
                cov = float(((pa - ma) * (pb - mb)).mean())
                ssim = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (sa * sa + sb * sb + c2))
                ncc = cov / (sa * sb + 1e-4)
                sim = (0.35 * ssim + 0.65 * ncc) if is_manga else (0.50 * ssim + 0.50 * ncc)
                rd = float(np.abs(a[y0:y1, x0:x1][pm].astype(np.float32) - b[y0:y1, x0:x1][pm].astype(np.float32)).mean()) / 255.0
                if not is_manga and rd > 0.16:
                    sim -= min(0.45, (rd - 0.16) * 1.5)
                sim = max(-1.0, min(1.0, sim))
                sims.append(sim)
                if sim >= match_th:
                    cols.append(rd)
        arr = np.array(sims, dtype=np.float32)
        return n_valid, len(sims), float((arr >= match_th).mean()), float(np.median(arr)), float(np.percentile(arr, 75)), float(np.median(cols))

    for is_manga in (False, True):
        for use_mask in (None, mask):
            fast_full = compare_aligned_patches(img_a, img_b, valid_mask=use_mask, is_manga=is_manga, compute_pixel_diff=True)
            fast_grid = compare_aligned_patches(img_a, img_b, valid_mask=use_mask, is_manga=is_manga, compute_pixel_diff=False)
            nv, nt, mr, med, p75, col = _naive_grid(img_a, img_b, use_mask, is_manga)
            assert fast_full.n_valid_patches == nv == fast_grid.n_valid_patches
            assert fast_full.n_textured_patches == nt == fast_grid.n_textured_patches
            assert abs(fast_full.textured_match_ratio - mr) < 1e-5
            assert abs(fast_full.median_sim - med) < 1e-4
            assert abs(fast_full.p75_sim - p75) < 1e-4
            assert abs(fast_full.mean_color_diff - col) < 1e-4
            assert abs(fast_grid.median_sim - fast_full.median_sim) < 1e-6


def test_blas_sift_matcher_and_multi_tier_cache_and_native_thread_guard(tmp_path: Path) -> None:
    import cv2
    from imgdedup.pipeline import _single_threaded_native_libs
    from imgdedup.verify_cpu import _compact_descriptors, _match_l2_ratio_blas

    rng = np.random.default_rng(42)
    des_a = rng.integers(0, 200, size=(200, 128)).astype(np.float32)
    des_b = des_a[:80].copy()
    # Add mild jitter to matching rows + random distractors
    des_b += rng.integers(-3, 4, size=des_b.shape).astype(np.float32)
    des_b = np.clip(des_b, 0.0, 255.0)
    des_b = np.vstack([des_b, rng.integers(0, 200, size=(120, 128)).astype(np.float32)])

    # Compare BFMatcher vs BLAS on both float32 and uint8 compacted descriptors
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    knn = bf.knnMatch(des_b, des_a, k=2)
    q_bf, t_bf, used = [], [], set()
    for m, n in knn:
        if m.distance < 0.75 * n.distance and m.trainIdx not in used:
            q_bf.append(m.queryIdx)
            t_bf.append(m.trainIdx)
            used.add(m.trainIdx)

    c_a, n2_a = _compact_descriptors("sift", des_a)
    c_b, n2_b = _compact_descriptors("sift", des_b)
    assert c_a is not None and c_a.dtype == np.uint8
    assert c_b is not None and c_b.dtype == np.uint8
    q_blas, t_blas = _match_l2_ratio_blas(c_b, c_a, ratio=0.75, norm2_b=n2_b, norm2_a=n2_a)
    assert q_blas == q_bf
    assert t_blas == t_bf

    # Native thread guard sets cv2 threads to 1 inside context, yields worker_init, and restores afterward
    orig_cv = cv2.getNumThreads()
    with _single_threaded_native_libs() as worker_init:
        assert callable(worker_init)
        worker_init()
        assert cv2.getNumThreads() == 1
    assert cv2.getNumThreads() == orig_cv

    # Multi-tier cache serves patch thumbs and keypoints without re-decoding evicted 640px images
    img_paths = []
    for i in range(20):
        arr = rng.integers(0, 256, size=(480, 360, 3), dtype=np.uint8)
        p = tmp_path / f"t_{i}.png"
        Image.fromarray(arr).save(p)
        img_paths.append(p)

    vcache = CPUVerifierCache(max_images=16, max_patch_images=32, max_keypoints=64)
    for i, p in enumerate(img_paths, start=1):
        vcache.get_patch_image(i, p)
        vcache.get_keypoints_entry(i, p, "sift")

    # Image 1 was evicted from _images (max_images=16), but must still hit patch & keypoint caches
    assert 1 not in vcache._images
    assert 1 in vcache._patch_images
    assert (1, "sift") in vcache._keypoints
    # Delete file on disk to prove cached patch & keypoints never re-read disk!
    img_paths[0].unlink()
    patch1 = vcache.get_patch_image(1, img_paths[0])
    assert max(patch1.shape[:2]) <= 384
    pts1, des1, norm2_1, hw1 = vcache.get_keypoints_entry(1, img_paths[0], "sift")
    assert hw1 == (480, 360)
    assert pts1.flags.writeable is False
