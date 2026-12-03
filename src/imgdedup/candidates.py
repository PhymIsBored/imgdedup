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
    phash_center_full: int = 12
    phash_edge: int = 11
    dl_cosine: float = 0.78

    @classmethod
    def for_profile(cls, profile: ScanProfile) -> "CandidateThresholds":
        if profile == ScanProfile.MEME:
            return cls(
                phash_full=16,
                dhash_full=14,
                phash_body=16,
                phash_center=13,
                phash_center_full=13,
                phash_edge=12,
                dl_cosine=0.76,
            )
        if profile == ScanProfile.MANGA:
            # Manga pages share white margins, gutters, and rectangular panel frames, so overly
            # loose single-view dHash / edge-pHash / cross-crop thresholds cause quadratic explosions
            # across multi-chapter collections while adding almost no true duplicate recall.
            return cls(
                phash_full=14,
                dhash_full=12,
                phash_body=14,
                phash_center=11,
                phash_center_full=12,
                phash_edge=12,
                dl_cosine=0.80,
            )
        if profile == ScanProfile.GENERAL:
            return cls(
                phash_full=14,
                dhash_full=12,
                phash_body=14,
                phash_center=10,
                phash_center_full=11,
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
    max_weak_per_image: int | None = 20,
    strong_hamming_cap: int = 8,
) -> list[CandidatePair]:
    """Retrieve candidate duplicate pairs using vectorized multi-view Hamming search.

    Strong hits (min_hamming <= `strong_hamming_cap` or >= 2 agreeing hash views) are always
    retained unconditionally. Weak single-view hits are symmetrically capped to the best
    `max_weak_per_image` neighbors per image so blank/border-heavy pages cannot trigger
    quadratic candidate explosions on large manga folders.
    """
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

    strong_candidates: dict[tuple[int, int], CandidatePair] = {}
    weak_candidates: dict[tuple[int, int], CandidatePair] = {}
    weak_adj: dict[int, list[tuple[int, tuple[int, int]]]] = {}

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

        # Adaptive edge bonus for detected manga pairs only when not already using the MANGA profile
        if scan_profile != ScanProfile.MANGA:
            manga_pair = is_manga[start:end, None] | is_manga[None, col_slice]
            edge_th: np.ndarray | int = np.where(manga_pair, th.phash_edge + 2, th.phash_edge)
        else:
            edge_th = th.phash_edge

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

            min_d = min(dists) if dists else 64
            cand = CandidatePair(
                id_a=key[0],
                id_b=key[1],
                source="perceptual",
                min_hamming=min_d if dists else None,
                reasons=reasons,
            )

            is_strong = (len(reasons) >= 2) or (min_d <= strong_hamming_cap)
            if is_strong or max_weak_per_image is None:
                strong_candidates[key] = cand
            else:
                weak_candidates[key] = cand
                weak_adj.setdefault(key[0], []).append((min_d, key))
                weak_adj.setdefault(key[1], []).append((min_d, key))

    if max_weak_per_image is not None and weak_candidates:
        cap = max(1, int(max_weak_per_image))
        hub_limit = cap * 4
        hub_nodes = {nid for nid, entries in weak_adj.items() if len(entries) > hub_limit}
        top_by_node: dict[int, set[tuple[int, int]]] = {}
        for nid, entries in weak_adj.items():
            if len(entries) <= cap:
                top_by_node[nid] = {k for _, k in entries}
            else:
                entries.sort(key=lambda item: (item[0], item[1]))
                top_by_node[nid] = {k for _, k in entries[:cap]}

        for k, cand in weak_candidates.items():
            a, b = k
            a_hub = a in hub_nodes
            b_hub = b in hub_nodes
            if a_hub and b_hub:
                keep = (k in top_by_node[a]) and (k in top_by_node[b])
            elif a_hub:
                keep = k in top_by_node[a]
            elif b_hub:
                keep = k in top_by_node[b]
            else:
                keep = (k in top_by_node[a]) or (k in top_by_node[b])
            if keep:
                strong_candidates[k] = cand

    return list(strong_candidates.values())


def find_dl_candidates(
    image_ids: list[int],
    embeddings: np.ndarray,
    *,
    cosine_threshold: float = 0.78,
    top_k: int | None = 15,
    high_sim_unlimited: float = 0.92,
    block_size: int = 512,
) -> list[CandidatePair]:
    """Find candidate pairs from L2-normalized deep visual embeddings via cosine similarity.

    Uses symmetric full-row top-K selection (keeping the union of both endpoints' top-K
    neighbors above `cosine_threshold`, plus all neighbors >= `high_sim_unlimited`).
    This prevents semantic models like DINOv2 from creating giant quadratic cliques across
    thousands of same-artist manga pages while preserving full recall on duplicate clusters.
    """
    n = len(image_ids)
    if n < 2 or embeddings.shape[0] != n:
        return []

    emb = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-8)

    cand_map: dict[tuple[int, int], CandidatePair] = {}
    k_cap = max(1, int(top_k)) if top_k is not None else None

    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        # Full row block against all n columns so top-K is symmetric and order-independent
        sims = emb[start:end] @ emb.T  # (block, n)

        # Mask self-similarity on the diagonal
        row_arange = np.arange(end - start)
        sims[row_arange, start + row_arange] = -2.0

        for rr in range(end - start):
            row_sims = sims[rr]
            above = np.nonzero(row_sims >= cosine_threshold)[0]
            if above.size == 0:
                continue

            if k_cap is not None and above.size > k_cap:
                vals = row_sims[above]
                high_mask = vals >= high_sim_unlimited
                top_local = np.argpartition(-vals, k_cap - 1)[:k_cap]
                if np.any(high_mask):
                    selected_local = np.union1d(top_local, np.nonzero(high_mask)[0])
                    chosen_cols = above[selected_local]
                else:
                    chosen_cols = above[top_local]
            else:
                chosen_cols = above

            i = start + rr
            id_i = int(image_ids[i])
            for j in chosen_cols.tolist():
                id_j = int(image_ids[j])
                if id_i == id_j:
                    continue
                key = (id_i, id_j) if id_i < id_j else (id_j, id_i)
                sim = float(row_sims[j])
                prev = cand_map.get(key)
                if prev is None:
                    cand_map[key] = CandidatePair(
                        id_a=key[0],
                        id_b=key[1],
                        source="dl_embedding",
                        dl_similarity=sim,
                        reasons=[f"dl_cos={sim:.3f}"],
                    )
                elif prev.dl_similarity is None or sim > prev.dl_similarity:
                    prev.dl_similarity = sim
                    prev.reasons = [f"dl_cos={sim:.3f}"]

    return list(cand_map.values())


def prune_perceptual_candidates_with_dl(
    cand_map: dict[tuple[int, int], CandidatePair],
    emb_by_id: dict[int, np.ndarray],
    *,
    min_cosine: float = 0.55,
    keep_tight_hamming: int = 6,
) -> int:
    """Prune weak perceptual-only hash collisions using already-computed DL embeddings.

    Vectorized dot-product check (<5 ms for 100k pairs): drops perceptual-only pairs whose
    DL cosine similarity is below `min_cosine`, while always preserving very tight hash hits
    (`min_hamming <= keep_tight_hamming`) as a safety net. Attaches `dl_similarity` to
    surviving perceptual candidates.
    """
    if not cand_map or not emb_by_id:
        return 0

    keys_to_check: list[tuple[int, int]] = []
    for key, cand in cand_map.items():
        if cand.source != "perceptual":
            continue
        if key[0] in emb_by_id and key[1] in emb_by_id:
            keys_to_check.append(key)

    if not keys_to_check:
        return 0

    # Ensure matching embedding dimensions before vectorized dot product
    first_dim = int(emb_by_id[keys_to_check[0][0]].size)
    valid_keys = [
        k
        for k in keys_to_check
        if int(emb_by_id[k[0]].size) == first_dim and int(emb_by_id[k[1]].size) == first_dim
    ]
    if not valid_keys:
        return 0

    pruned = 0
    chunk_size = 16_384
    for start in range(0, len(valid_keys), chunk_size):
        chunk = valid_keys[start : start + chunk_size]
        mat_a = np.stack([emb_by_id[k[0]] for k in chunk], axis=0).astype(np.float32, copy=False)
        mat_b = np.stack([emb_by_id[k[1]] for k in chunk], axis=0).astype(np.float32, copy=False)
        na = np.linalg.norm(mat_a, axis=1)
        nb = np.linalg.norm(mat_b, axis=1)
        dots = np.einsum("ij,ij->i", mat_a, mat_b) / np.maximum(na * nb, 1e-8)

        for key, sim_val in zip(chunk, dots.tolist()):
            cand = cand_map[key]
            sim = float(sim_val)
            cand.dl_similarity = sim
            is_tight = cand.min_hamming is not None and cand.min_hamming <= keep_tight_hamming
            if (not is_tight) and sim < min_cosine:
                del cand_map[key]
                pruned += 1

    return pruned
