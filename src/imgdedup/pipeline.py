"""Multi-path duplicate detection pipeline orchestrator."""

from __future__ import annotations

import ctypes
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from imgdedup.candidates import (
    CandidateThresholds,
    find_dl_candidates,
    find_perceptual_candidates,
    prune_perceptual_candidates_with_dl,
)
from imgdedup.db import DedupDB
from imgdedup.features import extract_features
from imgdedup.io_utils import (
    active_hash_prefix,
    compute_content_hash,
    discover_images,
    load_image_rgb,
)
from imgdedup.models import (
    CandidatePair,
    DLMode,
    DuplicateGroup,
    GroupMember,
    ImageRecord,
    MatchPairRecord,
    MatchType,
    OCRMode,
    OCRResult,
    ReviewStatus,
    ScanProfile,
    ScanStats,
    VerificationResult,
)
from imgdedup.ocr import DEFAULT_OCR_MODEL, OCREngine, ocr_backend_status
from imgdedup.policy import evaluate_language_policy, parse_prefer_langs
from imgdedup.verify_cpu import CPUVerifierCache, verify_pair_cpu
from imgdedup.verify_dl import DEFAULT_DINOV2_MODEL, DLEmbedder, _clear_cuda_cache, dl_backend_status

ProgressCallback = Callable[[str, int, int], None]

_LOSSLESS_FORMATS = frozenset({"PNG", "JXL", "TIFF", "TIF", "BMP", "WEBP"})


@contextmanager
def _single_threaded_native_libs() -> Iterator[Callable[[], None]]:
    """Temporarily set OpenCV, OpenMP, and BLAS inner thread pools to 1 for a Python worker pool.

    Yields a `worker_init` callable suitable for `ThreadPoolExecutor(initializer=...)` because
    OpenMP (`libgomp`) and OpenBLAS local thread limits are thread-local per pthread.
    """
    prev_cv_threads: int | None = None
    try:
        prev_cv_threads = int(cv2.getNumThreads())
        cv2.setNumThreads(1)
    except Exception:
        prev_cv_threads = None

    tp_ctx = None
    try:
        import threadpoolctl  # type: ignore[import-not-found]

        tp_ctx = threadpoolctl.threadpool_limits(limits=1)
        tp_ctx.__enter__()
    except Exception:
        tp_ctx = None

    restorers: list[tuple[Callable[[int], object], int]] = []
    worker_setters: list[Callable[[int], object]] = []

    lib_paths: list[str] = []
    try:
        with open("/proc/self/maps", "r", encoding="utf-8", errors="ignore") as fh:
            seen: set[str] = set()
            for line in fh:
                parts = line.split()
                if len(parts) < 6:
                    continue
                path = parts[-1]
                low = path.lower()
                if ".so" in low and any(
                    tok in low for tok in ("blas", "mkl", "blis", "gomp", "iomp", "omp")
                ):
                    if path not in seen:
                        seen.add(path)
                        lib_paths.append(path)
    except OSError:
        pass

    for path in lib_paths:
        try:
            lib = ctypes.CDLL(path)
            # Process-wide setters (only touch if threadpoolctl wasn't available)
            if tp_ctx is None:
                for get_name, set_name in (
                    ("openblas_get_num_threads", "openblas_set_num_threads"),
                    ("MKL_Get_Max_Threads", "MKL_Set_Num_Threads"),
                    ("bli_thread_get_num_threads", "bli_thread_set_num_threads"),
                ):
                    getter = getattr(lib, get_name, None)
                    setter = getattr(lib, set_name, None)
                    if getter is not None and setter is not None:
                        getter.restype = ctypes.c_int
                        setter.argtypes = [ctypes.c_int]
                        prev_n = int(getter())
                        if prev_n > 1:
                            setter(1)
                            restorers.append((setter, prev_n))
            # Thread-local setters needed inside each freshly-spawned worker thread
            for local_set_name in (
                "omp_set_num_threads",
                "openblas_set_num_threads_local",
                "MKL_Set_Num_Threads_Local",
            ):
                setter = getattr(lib, local_set_name, None)
                if setter is not None:
                    setter.argtypes = [ctypes.c_int]
                    worker_setters.append(setter)
        except Exception:
            continue

    def _worker_init() -> None:
        for setter in worker_setters:
            try:
                setter(1)
            except Exception:
                pass

    try:
        yield _worker_init
    finally:
        for setter, prev_n in reversed(restorers):
            try:
                setter(prev_n)
            except Exception:
                pass
        if tp_ctx is not None:
            try:
                tp_ctx.__exit__(None, None, None)
            except Exception:
                pass
        if prev_cv_threads is not None:
            try:
                cv2.setNumThreads(prev_cv_threads)
            except Exception:
                pass


def _index_single_image(path: Path, size: int, mtime_ns: int) -> ImageRecord | None:
    try:
        rgb, orig_w, orig_h, img_fmt = load_image_rgb(path, max_dim=768)
        feats = extract_features(rgb)
        return ImageRecord(
            id=None,
            path=str(path),
            file_size=size,
            mtime_ns=mtime_ns,
            content_hash=None,
            width=orig_w,
            height=orig_h,
            img_format=img_fmt,
            profile=feats.profile,
            is_monochrome=feats.is_monochrome,
            has_caption_bar=feats.has_caption_bar,
            caption_bar_top=feats.caption_bar_top,
            caption_bar_bottom=feats.caption_bar_bottom,
            entropy=feats.entropy,
            phash_full=feats.phash_full,
            dhash_full=feats.dhash_full,
            phash_center=feats.phash_center,
            phash_body=feats.phash_body,
            phash_edge=feats.phash_edge,
        )
    except Exception:
        return None


def _member_sort_key(rec: ImageRecord) -> tuple[int, int, str]:
    """Deterministic, neutral display ordering for group members (highest resolution/size first)."""
    return (-rec.pixel_count, -rec.file_size, rec.path)


def _cluster_pairs(
    records_by_id: dict[int, ImageRecord],
    pairs: list[MatchPairRecord],
) -> list[DuplicateGroup]:
    """Cluster verified pairs into connected duplicate groups."""
    if not pairs:
        return []

    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for p in pairs:
        union(p.id_a, p.id_b)

    comp_nodes: dict[int, set[int]] = {}
    for img_id in list(parent.keys()):
        comp_nodes.setdefault(find(img_id), set()).add(img_id)

    comp_pairs: dict[int, list[MatchPairRecord]] = {}
    for p in pairs:
        comp_pairs.setdefault(find(p.id_a), []).append(p)

    # Priority order for assigning group primary match type
    type_priority = {
        MatchType.EDITED_TEXT: 0,
        MatchType.EXACT: 1,
        MatchType.REENCODED: 2,
        MatchType.SIMILAR_VARIANT: 3,
    }

    raw_groups: list[DuplicateGroup] = []
    for root, node_ids in comp_nodes.items():
        if len(node_ids) < 2:
            continue
        gpairs = comp_pairs.get(root, [])
        if not gpairs:
            continue

        present_types = {p.match_type for p in gpairs}
        if present_types == {MatchType.EXACT}:
            primary_type = MatchType.EXACT
        elif MatchType.EDITED_TEXT in present_types:
            primary_type = MatchType.EDITED_TEXT
        elif MatchType.SIMILAR_VARIANT in present_types:
            primary_type = MatchType.SIMILAR_VARIANT
        else:
            primary_type = MatchType.REENCODED

        max_conf = max(p.confidence for p in gpairs)
        min_conf = min(p.confidence for p in gpairs)

        node_recs = [records_by_id[i] for i in node_ids if i in records_by_id]
        if len(node_recs) < 2:
            continue

        # Determine each member's strongest edge inside the group
        best_edge_by_id: dict[int, MatchPairRecord] = {}
        for p in gpairs:
            for endpoint in (p.id_a, p.id_b):
                prev = best_edge_by_id.get(endpoint)
                if prev is None or p.confidence > prev.confidence:
                    best_edge_by_id[endpoint] = p

        members: list[GroupMember] = []
        for rec in sorted(node_recs, key=_member_sort_key):
            assert rec.id is not None
            edge = best_edge_by_id.get(rec.id)
            members.append(
                GroupMember(
                    image=rec,
                    status=ReviewStatus.UNREVIEWED,
                    recommended_keep=False,
                    best_match_type=edge.match_type if edge else primary_type,
                    best_confidence=edge.confidence if edge else max_conf,
                    verification_path=edge.verification_path if edge else "",
                )
            )

        raw_groups.append(
            DuplicateGroup(
                group_id=0,
                primary_match_type=primary_type,
                max_confidence=max_conf,
                min_confidence=min_conf,
                members=members,
                pairs=gpairs,
            )
        )

    # Deterministic, helpful group ordering
    raw_groups.sort(
        key=lambda g: (
            type_priority.get(g.primary_match_type, 9),
            -len(g.members),
            -g.max_confidence,
            g.members[0].image.path,
        )
    )
    for idx, grp in enumerate(raw_groups, start=1):
        grp.group_id = idx

    return raw_groups


def run_ocr_on_groups(
    db: DedupDB,
    *,
    ocr_mode: OCRMode = OCRMode.AUTO,
    ocr_model: str = DEFAULT_OCR_MODEL,
    ocr_device: str | None = None,
    group_ids: list[int] | None = None,
    all_groups: bool = False,
    force: bool = False,
    strict_backend: bool = False,
    progress: ProgressCallback | None = None,
) -> tuple[str, int, int, int]:
    """Run cached OCR on duplicate group members (never standalone images).

    Returns `(backend_label, processed_count, cached_count, failed_count)`.
    """
    if ocr_mode == OCRMode.OFF and group_ids is None:
        return "off", 0, 0, 0

    def _report(stage: str, current: int, total: int) -> None:
        if progress is not None:
            progress(stage, current, total)

    groups = db.get_groups()
    if not groups:
        return "off", 0, 0, 0

    if group_ids is not None:
        wanted = set(group_ids)
        target_groups = [g for g in groups if g.group_id in wanted]
    elif all_groups:
        target_groups = groups
    elif ocr_mode == OCRMode.ALWAYS:
        # All non-exact groups (plus any group that has mixed types)
        target_groups = [g for g in groups if g.primary_match_type != MatchType.EXACT]
    else:
        # AUTO: enrich edited_text groups (where translations/captions actually differ)
        target_groups = [
            g
            for g in groups
            if g.primary_match_type == MatchType.EDITED_TEXT
            or any(p.match_type == MatchType.EDITED_TEXT for p in g.pairs)
        ]

    if not target_groups:
        return "off", 0, 0, 0

    req_dev = ocr_device or "auto"
    avail, status_msg = ocr_backend_status(ocr_model, req_dev)
    if not avail:
        if strict_backend or ocr_mode == OCRMode.ALWAYS:
            raise RuntimeError(status_msg)
        return "off", 0, 0, 0

    # Collect unique target ImageRecords across target groups
    target_records: dict[int, ImageRecord] = {}
    for g in target_groups:
        for m in g.members:
            if m.image.id is not None:
                target_records[m.image.id] = m.image

    if not target_records:
        return "off", 0, 0, 0

    engine = OCREngine(model=ocr_model, device=req_dev)
    try:
        try:
            engine.load()
        except Exception as exc:
            if strict_backend or ocr_mode == OCRMode.ALWAYS:
                raise
            return f"unavailable ({exc})", 0, 0, 0

        backend_id = engine.backend_id
        display_backend = engine.display_backend or backend_id
        cached_map = (
            {}
            if force
            else db.get_ocr_results_for_ids(list(target_records.keys()), backend_id=backend_id)
        )

        # Deduplicate byte-identical copies by content_hash so identical files run OCR once
        recs_to_run: list[ImageRecord] = []
        hash_representatives: dict[str, ImageRecord] = {}
        hash_clones: dict[str, list[ImageRecord]] = {}
        cached_count = 0

        for rec in sorted(target_records.values(), key=lambda r: r.path):
            assert rec.id is not None
            if rec.id in cached_map:
                cached_count += 1
                continue
            ch = rec.content_hash
            if ch:
                if ch in hash_representatives:
                    hash_clones.setdefault(ch, []).append(rec)
                    continue
                # Check if an already-cached record shares this content_hash
                donor_cached = next(
                    (
                        cached_map[oid]
                        for oid, orec in target_records.items()
                        if oid in cached_map and orec.content_hash == ch
                    ),
                    None,
                )
                if donor_cached is not None:
                    cloned = OCRResult(
                        image_id=rec.id,
                        backend_id=donor_cached.backend_id,
                        detected_lang=donor_cached.detected_lang,
                        lang_confidence=donor_cached.lang_confidence,
                        is_textless=donor_cached.is_textless,
                        full_text=donor_cached.full_text,
                        boxes=list(donor_cached.boxes),
                        lang_scores=dict(donor_cached.lang_scores),
                        script_counts=dict(donor_cached.script_counts),
                        text_box_count=donor_cached.text_box_count,
                        char_count=donor_cached.char_count,
                        word_count=donor_cached.word_count,
                        updated_at=time.time(),
                    )
                    db.save_ocr_result(cloned, commit=False)
                    cached_count += 1
                    continue
                hash_representatives[ch] = rec
            recs_to_run.append(rec)

        processed = 0
        failed = 0
        uncommitted = 0
        total_work = len(recs_to_run)
        _report(f"Running OCR ({ocr_model})", 0, total_work)

        for idx, rec in enumerate(recs_to_run, start=1):
            assert rec.id is not None
            try:
                res = engine.analyze_image(rec.path, image_id=rec.id)
                db.save_ocr_result(res, commit=False)
                processed += 1
                uncommitted += 1

                # Propagate identical result to byte-identical copies sharing content_hash
                if rec.content_hash and rec.content_hash in hash_clones:
                    for clone_rec in hash_clones[rec.content_hash]:
                        assert clone_rec.id is not None
                        cloned = OCRResult(
                            image_id=clone_rec.id,
                            backend_id=res.backend_id,
                            detected_lang=res.detected_lang,
                            lang_confidence=res.lang_confidence,
                            is_textless=res.is_textless,
                            full_text=res.full_text,
                            boxes=list(res.boxes),
                            lang_scores=dict(res.lang_scores),
                            script_counts=dict(res.script_counts),
                            text_box_count=res.text_box_count,
                            char_count=res.char_count,
                            word_count=res.word_count,
                            updated_at=res.updated_at,
                        )
                        db.save_ocr_result(cloned, commit=False)
                        uncommitted += 1
            except Exception:
                failed += 1

            if uncommitted >= 16:
                db.commit()
                uncommitted = 0
            _report(f"Running OCR ({ocr_model})", idx, total_work)

        if uncommitted > 0:
            db.commit()
        db.set_meta("last_ocr_backend", display_backend)
        return display_backend, processed, cached_count, failed
    finally:
        engine.unload()


def run_scan(
    roots: list[Path],
    db: DedupDB,
    *,
    recursive: bool = True,
    include_hidden: bool = False,
    prune_missing: bool = True,
    scan_profile: ScanProfile = ScanProfile.AUTO,
    dl_mode: DLMode = DLMode.AUTO,
    dl_recall: bool = False,
    dl_model: str = DEFAULT_DINOV2_MODEL,
    dl_device: str | None = None,
    onnx_model: Path | None = None,
    ocr_mode: OCRMode = OCRMode.AUTO,
    ocr_model: str = DEFAULT_OCR_MODEL,
    ocr_device: str | None = None,
    prefer_langs: list[str] | None = None,
    min_lang_confidence: float = 0.75,
    drop_textless: bool = False,
    allow_rotation: bool = False,
    exhaustive: bool = False,
    workers: int | None = None,
    progress: ProgressCallback | None = None,
) -> ScanStats:
    """Execute the multi-path scan pipeline and store results in SQLite."""
    t0 = time.perf_counter()
    stats = ScanStats()
    max_workers = workers or max(1, min(8, (os.cpu_count() or 4)))

    def _report(stage: str, current: int, total: int) -> None:
        if progress is not None:
            progress(stage, current, total)

    # ------------------------------------------------------------------
    # 0. Validate scan roots, discover files, and check fingerprint cache
    # ------------------------------------------------------------------
    for raw_root in roots:
        expanded = raw_root.expanduser()
        if not expanded.exists():
            raise FileNotFoundError(f"Scan root does not exist: {raw_root}")
        if expanded.is_symlink() and not expanded.is_dir():
            raise ValueError(f"Refusing symlinked file root: {raw_root}")
        if expanded.is_dir():
            # Verify root directory is readable before touching DB state
            os.listdir(expanded)
        else:
            with expanded.open("rb"):
                pass

    walk_errors: list[str] = []
    paths = discover_images(
        roots,
        recursive=recursive,
        include_hidden=include_hidden,
        errors=walk_errors,
    )
    stats.total_files = len(paths)
    active_path_strs = {str(p) for p in paths}

    # Never prune DB records if directory traversal encountered permission/IO errors
    if prune_missing and not walk_errors:
        db.prune_missing_paths(active_path_strs)

    existing_by_path = db.get_all_images_by_path()
    to_index: list[tuple[Path, int, int]] = []
    active_records: list[ImageRecord] = []

    for p in paths:
        try:
            st = p.stat()
        except OSError:
            stats.failed_files += 1
            continue
        p_str = str(p)
        cached = existing_by_path.get(p_str)
        if (
            cached is not None
            and cached.file_size == st.st_size
            and cached.mtime_ns == st.st_mtime_ns
            and cached.width > 0
            and cached.height > 0
        ):
            stats.cached_files += 1
            active_records.append(cached)
        else:
            to_index.append((p, st.st_size, st.st_mtime_ns))

    # Index new/changed files in parallel
    _report("Indexing images", 0, len(to_index))
    if to_index:
        done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(_index_single_image, p, sz, mt)
                for p, sz, mt in to_index
            ]
            for fut in as_completed(futs):
                rec = fut.result()
                done += 1
                if rec is None:
                    stats.failed_files += 1
                else:
                    db.upsert_image(rec)
                    active_records.append(rec)
                    stats.indexed_files += 1
                _report("Indexing images", done, len(to_index))
        db.commit()

    records_by_id: dict[int, ImageRecord] = {
        int(r.id): r for r in active_records if r.id is not None
    }

    # ------------------------------------------------------------------
    # 1. Stage 1: Exact Duplicates (size grouping + BLAKE3/SHA-256)
    # ------------------------------------------------------------------
    by_size: dict[int, list[ImageRecord]] = {}
    for rec in active_records:
        by_size.setdefault(rec.file_size, []).append(rec)

    active_prefix = active_hash_prefix()
    need_hash = [
        rec
        for group in by_size.values()
        if len(group) >= 2
        for rec in group
        if not rec.content_hash or not rec.content_hash.startswith(active_prefix)
    ]
    _report("Hashing exact candidates", 0, len(need_hash))
    if need_hash:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_map = {
                pool.submit(compute_content_hash, Path(rec.path)): rec
                for rec in need_hash
            }
            done = 0
            for fut in as_completed(fut_map):
                rec = fut_map[fut]
                done += 1
                try:
                    h = fut.result()
                    rec.content_hash = h
                    assert rec.id is not None
                    db.update_content_hash(rec.id, h)
                except OSError:
                    pass
                _report("Hashing exact candidates", done, len(need_hash))
        db.commit()

    by_hash: dict[str, list[ImageRecord]] = {}
    canonical_records: list[ImageRecord] = []
    verified_pairs: dict[tuple[int, int], MatchPairRecord] = {}

    for rec in active_records:
        if rec.content_hash and len(by_size.get(rec.file_size, ())) >= 2:
            by_hash.setdefault(rec.content_hash, []).append(rec)
        else:
            canonical_records.append(rec)

    for content_hash, recs in by_hash.items():
        ordered = sorted(recs, key=lambda r: (len(r.path), r.path))
        rep = ordered[0]
        canonical_records.append(rep)
        assert rep.id is not None
        for dup in ordered[1:]:
            assert dup.id is not None
            key = (min(rep.id, dup.id), max(rep.id, dup.id))
            verified_pairs[key] = MatchPairRecord(
                id_a=key[0],
                id_b=key[1],
                match_type=MatchType.EXACT,
                confidence=1.0,
                verification_path="exact_hash",
                details={"content_hash": content_hash, "file_size": rep.file_size},
            )
            stats.exact_pairs += 1

    # ------------------------------------------------------------------
    # 2. Stage 2: Fast CPU Candidate Retrieval
    # ------------------------------------------------------------------
    _report("Retrieving perceptual candidates", 0, len(canonical_records))
    cand_map: dict[tuple[int, int], CandidatePair] = {}

    if exhaustive and len(canonical_records) <= 250:
        for i in range(len(canonical_records)):
            id_a = int(canonical_records[i].id)  # type: ignore[arg-type]
            for j in range(i + 1, len(canonical_records)):
                id_b = int(canonical_records[j].id)  # type: ignore[arg-type]
                key = (min(id_a, id_b), max(id_a, id_b))
                cand_map[key] = CandidatePair(
                    id_a=key[0], id_b=key[1], source="exhaustive", reasons=["exhaustive"]
                )
    else:
        for cand in find_perceptual_candidates(canonical_records, scan_profile=scan_profile):
            key = (min(cand.id_a, cand.id_b), max(cand.id_a, cand.id_b))
            cand_map[key] = cand
    _report("Retrieving perceptual candidates", len(canonical_records), len(canonical_records))

    # ------------------------------------------------------------------
    # Optional DL Backend Initialization & Global DL Recall Retrieval
    # ------------------------------------------------------------------
    embedder: DLEmbedder | None = None
    if dl_mode != DLMode.OFF:
        avail, backend_label = dl_backend_status(onnx_model, model_name=dl_model)
        if avail:
            embedder = DLEmbedder(model_name=dl_model, onnx_model=onnx_model, device=dl_device)
            stats.dl_backend_used = backend_label
        else:
            stats.dl_backend_used = "unavailable (install dl extra / nix develop .#dl)"

    if embedder is not None and dl_recall and len(canonical_records) >= 2:
        # Ensure embedder is loaded so backend_id is resolved for cache key;
        # degrade gracefully to CPU if model weights cannot be loaded (e.g. offline).
        try:
            embedder._ensure_loaded()
        except Exception as exc:
            stats.dl_backend_used = f"fallback_cpu ({exc})"
            embedder = None

    if embedder is not None and dl_recall and len(canonical_records) >= 2:
        model_key = embedder.backend_id
        stats.dl_backend_used = embedder.display_backend

        canon_ids = [int(r.id) for r in canonical_records if r.id is not None]
        cached_embs = db.get_dl_embeddings(canon_ids, model_key)
        missing_recs = [r for r in canonical_records if r.id not in cached_embs]

        _report("Computing DL embeddings", 0, len(missing_recs))
        batch_size = 16 if embedder.is_gpu else 4
        done = 0
        uncommitted = 0
        for start in range(0, len(missing_recs), batch_size):
            chunk = missing_recs[start : start + batch_size]
            try:
                bundles = embedder.embed_paths_batch(
                    [r.path for r in chunk],
                    with_patches=False,
                    batch_size=batch_size,
                )
            except Exception as exc:
                stats.dl_backend_used = f"fallback_cpu ({exc})"
                embedder = None
                break
            for rec in chunk:
                assert rec.id is not None
                bundle = bundles.get(rec.path)
                if bundle is not None and np.isfinite(bundle.global_emb).all():
                    cached_embs[rec.id] = bundle.global_emb
                    db.upsert_dl_embedding(rec.id, model_key, bundle.global_emb)
                    uncommitted += 1
            if uncommitted >= 64:
                db.commit()
                uncommitted = 0
            done += len(chunk)
            _report("Computing DL embeddings", done, len(missing_recs))
        if uncommitted > 0:
            db.commit()

        emb_ids = [i for i in canon_ids if i in cached_embs]
        if len(emb_ids) >= 2:
            # Guard against mismatched embedding dimensions in cache before stacking
            dim_counts: dict[int, int] = {}
            for i in emb_ids:
                d = int(cached_embs[i].size)
                dim_counts[d] = dim_counts.get(d, 0) + 1
            target_dim = max(dim_counts, key=lambda d: dim_counts[d])
            emb_ids = [i for i in emb_ids if int(cached_embs[i].size) == target_dim]
        if len(emb_ids) >= 2:
            # Cross-prune weak perceptual-only hash collisions using the already-computed
            # DL embeddings before adding top-K DL recall candidates.
            prune_perceptual_candidates_with_dl(
                cand_map,
                cached_embs,
                min_cosine=0.55,
                keep_tight_hamming=6,
            )

            emb_mat = np.stack([cached_embs[i] for i in emb_ids], axis=0)
            th = CandidateThresholds.for_profile(scan_profile)
            dl_cands = find_dl_candidates(
                emb_ids,
                emb_mat,
                cosine_threshold=th.dl_cosine,
                top_k=15,
                high_sim_unlimited=0.92,
            )
            for cand in dl_cands:
                key = (min(cand.id_a, cand.id_b), max(cand.id_a, cand.id_b))
                if key not in cand_map:
                    cand_map[key] = cand
                    stats.dl_recall_candidates += 1
                else:
                    cand_map[key].dl_similarity = cand.dl_similarity
                    cand_map[key].reasons.extend(cand.reasons)

    # Sort by (id_a, id_b) for strong LRU image/keypoint cache locality and deterministic order
    all_candidates = sorted(cand_map.values(), key=lambda c: (c.id_a, c.id_b))
    stats.candidate_pairs = len(all_candidates)

    # ------------------------------------------------------------------
    # 3. Stage 3: Fast Multi-Threaded CPU Verification (Patches + RANSAC)
    # ------------------------------------------------------------------
    ambiguous_results: list[tuple[CandidatePair, VerificationResult]] = []
    cpu_moderate_matches: list[tuple[CandidatePair, VerificationResult]] = []
    vcache = CPUVerifierCache(max_images=512, max_patch_images=2048, max_keypoints=4096)

    def _consume_cpu_result(cand: CandidatePair, res: VerificationResult) -> None:
        if res.is_match and res.match_type is not None:
            key = (min(res.id_a, res.id_b), max(res.id_a, res.id_b))
            verified_pairs[key] = MatchPairRecord(
                id_a=key[0],
                id_b=key[1],
                match_type=res.match_type,
                confidence=res.confidence,
                verification_path=res.verification_path,
                details=res.details,
            )
            stats.cpu_verified_pairs += 1
            # In ALWAYS mode, cross-check lower-confidence CPU matches with DL too
            if dl_mode == DLMode.ALWAYS and res.confidence < 0.86:
                cpu_moderate_matches.append((cand, res))
        elif res.ambiguous:
            ambiguous_results.append((cand, res))

    total_cands = len(all_candidates)
    stage3_workers = (
        max(1, int(workers))
        if workers is not None
        else max(1, min(32, (os.cpu_count() or 4)))
    )
    report_stride = 1 if total_cands <= 200 else min(16, max(1, total_cands // 200))
    _report("Verifying candidates (CPU)", 0, total_cands)

    try:
        if stage3_workers <= 1 or total_cands < 16:
            for idx, cand in enumerate(all_candidates, start=1):
                rec_a = records_by_id.get(cand.id_a)
                rec_b = records_by_id.get(cand.id_b)
                if rec_a is None or rec_b is None:
                    continue
                res = verify_pair_cpu(
                    rec_a,
                    rec_b,
                    cand,
                    scan_profile=scan_profile,
                    allow_rotation=allow_rotation,
                    verifier_cache=vcache,
                )
                _consume_cpu_result(cand, res)
                if idx % report_stride == 0 or idx == total_cands:
                    _report("Verifying candidates (CPU)", idx, total_cands)
        else:
            # Sliding-window submission avoids chunk-boundary stalls while preserving id_a locality
            max_in_flight = max(32, stage3_workers * 8)
            cand_iter = iter(all_candidates)
            in_flight: dict[Future[VerificationResult], CandidatePair] = {}
            done = 0

            def _refill(pool: ThreadPoolExecutor) -> None:
                nonlocal done
                while len(in_flight) < max_in_flight:
                    cand = next(cand_iter, None)
                    if cand is None:
                        break
                    rec_a = records_by_id.get(cand.id_a)
                    rec_b = records_by_id.get(cand.id_b)
                    if rec_a is None or rec_b is None:
                        done += 1
                        continue
                    fut = pool.submit(
                        verify_pair_cpu,
                        rec_a,
                        rec_b,
                        cand,
                        scan_profile=scan_profile,
                        allow_rotation=allow_rotation,
                        verifier_cache=vcache,
                    )
                    in_flight[fut] = cand

            with _single_threaded_native_libs() as worker_init, ThreadPoolExecutor(
                max_workers=stage3_workers, initializer=worker_init
            ) as pool:
                _refill(pool)
                while in_flight:
                    completed, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                    for fut in completed:
                        cand = in_flight.pop(fut)
                        res = fut.result()
                        _consume_cpu_result(cand, res)
                        done += 1
                        if done % report_stride == 0 or done == total_cands:
                            _report("Verifying candidates (CPU)", done, total_cands)
                    _refill(pool)
            if done < total_cands:
                _report("Verifying candidates (CPU)", total_cands, total_cands)
    finally:
        vcache.clear()

    ambiguous_results.sort(key=lambda item: (item[0].id_a, item[0].id_b))
    cpu_moderate_matches.sort(key=lambda item: (item[0].id_a, item[0].id_b))

    # ------------------------------------------------------------------
    # 4. Stage 4: Adaptive Deep-Learning Escalation
    # ------------------------------------------------------------------
    if embedder is not None and (ambiguous_results or cpu_moderate_matches):
        to_escalate = list(ambiguous_results) + list(cpu_moderate_matches)
        _report("Verifying uncertain pairs (DL)", 0, len(to_escalate))
        for idx, (cand, cpu_res) in enumerate(to_escalate, start=1):
            rec_a = records_by_id.get(cand.id_a)
            rec_b = records_by_id.get(cand.id_b)
            if rec_a is None or rec_b is None:
                continue
            stats.dl_escalated_pairs += 1
            dl_res = embedder.verify_pair(rec_a, rec_b, cpu_res)
            if embedder._load_error is not None:
                stats.dl_backend_used = f"fallback_cpu ({embedder._load_error})"
                break
            key = (min(dl_res.id_a, dl_res.id_b), max(dl_res.id_a, dl_res.id_b))

            if dl_res.is_match and dl_res.match_type is not None:
                if key in verified_pairs:
                    # Fuse CPU + DL confidence & details
                    prev = verified_pairs[key]
                    fused_conf = round(max(prev.confidence, 0.5 * (prev.confidence + dl_res.confidence)), 4)
                    verified_pairs[key] = MatchPairRecord(
                        id_a=key[0],
                        id_b=key[1],
                        match_type=prev.match_type,
                        confidence=fused_conf,
                        verification_path=f"{prev.verification_path}+{dl_res.verification_path}",
                        details={**prev.details, **dl_res.details},
                    )
                else:
                    verified_pairs[key] = MatchPairRecord(
                        id_a=key[0],
                        id_b=key[1],
                        match_type=dl_res.match_type,
                        confidence=dl_res.confidence,
                        verification_path=dl_res.verification_path,
                        details=dl_res.details,
                    )
                    stats.dl_confirmed_pairs += 1
            elif key in verified_pairs and dl_mode == DLMode.ALWAYS:
                # DL double-check rejected a weak CPU match -> remove false positive
                if dl_res.details.get("dl_global_cos", 1.0) < 0.65:
                    del verified_pairs[key]

            _report("Verifying uncertain pairs (DL)", idx, len(to_escalate))
        if embedder._load_error is None and embedder.display_backend:
            stats.dl_backend_used = embedder.display_backend

    # Release Stage 4 DL model VRAM before clustering / optional Stage 6 GPU OCR
    if embedder is not None:
        embedder = None
        _clear_cuda_cache()

    # ------------------------------------------------------------------
    # 5. Stage 5: Cluster into Duplicate Groups & Save to SQLite
    # ------------------------------------------------------------------
    pair_list = list(verified_pairs.values())
    groups = _cluster_pairs(records_by_id, pair_list)
    db.replace_matches_and_groups(pair_list, groups)

    db.set_meta("last_scan_roots", json.dumps([str(r.expanduser().resolve()) for r in roots]))
    db.set_meta("last_scan_time", str(time.time()))
    db.set_meta("last_dl_backend", stats.dl_backend_used)

    # ------------------------------------------------------------------
    # 6. Stage 6: Lazy OCR on Duplicate Groups (never standalone images)
    # ------------------------------------------------------------------
    eff_prefer_langs = parse_prefer_langs(prefer_langs) if prefer_langs else None
    eff_ocr_mode = ocr_mode
    if eff_prefer_langs and eff_ocr_mode == OCRMode.OFF:
        # Passing --prefer-lang implies running OCR on non-exact duplicate groups
        eff_ocr_mode = OCRMode.ALWAYS

    if eff_ocr_mode != OCRMode.OFF and groups:
        eff_ocr_dev = ocr_device if ocr_device is not None else (dl_device or "auto")
        ocr_backend, ocr_proc, ocr_cached, ocr_fail = run_ocr_on_groups(
            db,
            ocr_mode=eff_ocr_mode,
            ocr_model=ocr_model,
            ocr_device=eff_ocr_dev,
            strict_backend=bool(eff_prefer_langs),
            progress=progress,
        )
        stats.ocr_backend_used = ocr_backend
        stats.ocr_images_processed = ocr_proc
        stats.ocr_images_cached = ocr_cached
        stats.ocr_images_failed = ocr_fail

    # ------------------------------------------------------------------
    # 7. Stage 7: Optional Language-Preference Auto-Flagging
    # ------------------------------------------------------------------
    if eff_prefer_langs and groups:
        hydrated_groups = db.get_groups()
        policy_eval = evaluate_language_policy(
            hydrated_groups,
            prefer_langs=eff_prefer_langs,
            min_confidence=min_lang_confidence,
            drop_textless=drop_textless,
            allow_rotation=allow_rotation,
        )
        raw_decisions = [
            (d.image_id, d.status, d.note) for d in policy_eval.all_decisions
        ]
        kept_n, del_n = db.apply_flag_decisions(raw_decisions)
        stats.auto_flagged_keep = kept_n
        stats.auto_flagged_delete = del_n
        stats.auto_flagged_groups = policy_eval.groups_with_flags
        stats.auto_skipped_ambiguous_groups = policy_eval.groups_skipped

    stats.total_groups = len(groups)
    stats.elapsed_seconds = round(time.perf_counter() - t0, 3)
    return stats
