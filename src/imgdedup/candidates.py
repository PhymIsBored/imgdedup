"""Fast vectorized candidate pair retrieval via multi-view perceptual hashes and DL embeddings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from imgdedup.models import CandidatePair, ImageProfile, ImageRecord, ScanProfile

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass(slots=True)
class CandidateThresholds:
    phash_full: int = 16
    dhash_full: int = 14
    phash_body: int = 16
    phash_center: int = 11
    phash_center_full: int = 14
    phash_edge: int = 11
    dl_cosine: float = 0.78

    @classmethod
    def for_profile(cls, profile: ScanProfile) -> "CandidateThresholds":
        if profile == ScanProfile.MEME:
            return cls(
                phash_full=16,
                dhash_full=15,
                phash_body=16,
                phash_center=13,
                phash_center_full=15,
                phash_edge=12,
                dl_cosine=0.75,
            )
        if profile == ScanProfile.MANGA:
            return cls(
                phash_full=16,
                dhash_full=16,
                phash_body=15,
                phash_center=12,
                phash_center_full=15,
                phash_edge=14,
                dl_cosine=0.76,
            )
        if profile == ScanProfile.GENERAL:
            return cls(
                phash_full=14,
                dhash_full=13,
                phash_body=14,
                phash_center=10,
                phash_center_full=12,
                phash_edge=10,
                dl_cosine=0.80,
            )
        # AUTO: generous enough for memes, crops & translated manga, filtered strictly by Stage 3 verifier
        return cls()


def _hamming_block(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise Hamming distances between uint64 arrays `a` (M,) and `b` (N,)."""
    xor = np.bitwise_xor(a[:, None], b[None, :])
    # View each uint64 as 8 uint8 bytes and sum lookup-table popcounts
    byte_view = xor.view(np.uint8).reshape(a.shape[0], b.shape[0], 8)
    return _POPCOUNT_LUT[byte_view].sum(axis=2, dtype=np.uint8)


def find_perceptual_candidates(
    records: list[ImageRecord],
    *,
    scan_profile: ScanProfile = ScanProfile.AUTO,
    thresholds: CandidateThresholds | None = None,
    block_size: int = 256,
) -> list[CandidatePair]:
    """Retrieve candidate duplicate pairs using vectorized multi-view Hamming search."""
    n = len(records)
    if n < 2:
        return []

    th = thresholds or CandidateThresholds.for_profile(scan_profile)

    ids = [r.id for r in records]
    assert all(i is not None for i in ids), "All records must have DB IDs before candidate search"

    ph_full = np.array([r.phash_full for r in records], dtype=np.uint64)
    dh_full = np.array([r.dhash_full for r in records], dtype=np.uint64)
    ph_body = np.array([r.phash_body for r in records], dtype=np.uint64)
    ph_center = np.array([r.phash_center for r in records], dtype=np.uint64)
    ph_edge = np.array([r.phash_edge for r in records], dtype=np.uint64)
    is_manga = np.array([r.profile == ImageProfile.MANGA for r in records], dtype=bool)
    has_bar = np.array([r.has_caption_bar for r in records], dtype=bool)

    candidates: dict[tuple[int, int], CandidatePair] = {}

    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        # Compare rows [start:end] against columns [start:n] (upper triangle only)
        col_slice = slice(start, n)

        d_full = _hamming_block(ph_full[start:end], ph_full[col_slice])
        d_dhash = _hamming_block(dh_full[start:end], dh_full[col_slice])
        d_body = _hamming_block(ph_body[start:end], ph_body[col_slice])
        d_center = _hamming_block(ph_center[start:end], ph_center[col_slice])
        d_edge = _hamming_block(ph_edge[start:end], ph_edge[col_slice])
        # Cross-view crop check: an uncropped image's center hash matches a cropped variant's full hash
        d_crop = np.minimum(
            _hamming_block(ph_center[start:end], ph_full[col_slice]),
            _hamming_block(ph_full[start:end], ph_center[col_slice]),
        )

        # Adaptive edge threshold bonus for manga/line-art pairs
        manga_pair = is_manga[start:end, None] | is_manga[None, col_slice]
        edge_th = np.where(manga_pair, th.phash_edge + 2, th.phash_edge)

        # Slightly boost center-crop tolerance when either image has a caption bar
        bar_pair = has_bar[start:end, None] | has_bar[None, col_slice]
        center_th = np.where(bar_pair, th.phash_center + 2, th.phash_center)

        hit_full = d_full <= th.phash_full
        hit_dhash = d_dhash <= th.dhash_full
        hit_body = d_body <= th.phash_body
        hit_center = d_center <= center_th
        hit_crop = d_crop <= th.phash_center_full
        hit_edge = d_edge <= edge_th

        hit_any = hit_full | hit_dhash | hit_body | hit_center | hit_crop | hit_edge

        # Mask out lower triangle and diagonal within the block
        rows_idx = np.arange(start, end)[:, None]
        cols_idx = np.arange(start, n)[None, :]
        hit_any &= cols_idx > rows_idx

        rel_rows, rel_cols = np.nonzero(hit_any)
        for rr, rc in zip(rel_rows.tolist(), rel_cols.tolist()):
            i = start + rr
            j = start + rc
            id_a = int(ids[i])  # type: ignore[arg-type]
            id_b = int(ids[j])  # type: ignore[arg-type]
            key = (id_a, id_b) if id_a < id_b else (id_b, id_a)

            reasons: list[str] = []
            dists: list[int] = []
            if hit_full[rr, rc]:
                v = int(d_full[rr, rc])
                reasons.append(f"phash={v}")
                dists.append(v)
            if hit_body[rr, rc]:
                v = int(d_body[rr, rc])
                reasons.append(f"body_phash={v}")
                dists.append(v)
            if hit_dhash[rr, rc]:
                v = int(d_dhash[rr, rc])
                reasons.append(f"dhash={v}")
                dists.append(v)
            if hit_center[rr, rc]:
                v = int(d_center[rr, rc])
                reasons.append(f"center_phash={v}")
                dists.append(v)
            if hit_crop[rr, rc]:
                v = int(d_crop[rr, rc])
                reasons.append(f"crop_phash={v}")
                dists.append(v)
            if hit_edge[rr, rc]:
                v = int(d_edge[rr, rc])
                reasons.append(f"edge_phash={v}")
                dists.append(v)

            candidates[key] = CandidatePair(
                id_a=key[0],
                id_b=key[1],
                source="perceptual",
                min_hamming=min(dists) if dists else None,
                reasons=reasons,
            )

    return list(candidates.values())


def find_dl_candidates(
    image_ids: list[int],
    embeddings: np.ndarray,
    *,
    cosine_threshold: float = 0.78,
    block_size: int = 512,
) -> list[CandidatePair]:
    """Find candidate pairs from L2-normalized deep visual embeddings via cosine similarity."""
    n = len(image_ids)
    if n < 2 or embeddings.shape[0] != n:
        return []

    emb = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-8)

    results: list[CandidatePair] = []
    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        sims = emb[start:end] @ emb[start:].T  # (block, n - start)

        rows_idx = np.arange(start, end)[:, None]
        cols_idx = np.arange(start, n)[None, :]
        mask = (sims >= cosine_threshold) & (cols_idx > rows_idx)

        rel_rows, rel_cols = np.nonzero(mask)
        for rr, rc in zip(rel_rows.tolist(), rel_cols.tolist()):
            i = start + rr
            j = start + rc
            id_a = image_ids[i]
            id_b = image_ids[j]
            key = (id_a, id_b) if id_a < id_b else (id_b, id_a)
            sim = float(sims[rr, rc])
            results.append(
                CandidatePair(
                    id_a=key[0],
                    id_b=key[1],
                    source="dl_embedding",
                    dl_similarity=sim,
                    reasons=[f"dl_cos={sim:.3f}"],
                )
            )

    return results
