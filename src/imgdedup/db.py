"""SQLite persistence layer for image fingerprints, match results, groups, and review flags."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote as url_quote

import numpy as np

from imgdedup.features import i64_to_u64, u64_to_i64
from imgdedup.models import (
    DuplicateGroup,
    GroupMember,
    ImageProfile,
    ImageRecord,
    MatchPairRecord,
    MatchType,
    OCRBox,
    OCRResult,
    ReviewStatus,
)

SCHEMA_VERSION = "2"
SUPPORTED_SCHEMA_VERSIONS = frozenset({"1", "2"})

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT UNIQUE NOT NULL,
    file_size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    content_hash TEXT,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    img_format TEXT NOT NULL DEFAULT '',
    profile TEXT NOT NULL DEFAULT 'photo',
    is_monochrome INTEGER NOT NULL DEFAULT 0,
    has_caption_bar INTEGER NOT NULL DEFAULT 0,
    caption_bar_top INTEGER NOT NULL DEFAULT 0,
    caption_bar_bottom INTEGER NOT NULL DEFAULT 0,
    entropy REAL NOT NULL DEFAULT 0.0,
    phash_full INTEGER NOT NULL DEFAULT 0,
    dhash_full INTEGER NOT NULL DEFAULT 0,
    phash_center INTEGER NOT NULL DEFAULT 0,
    phash_body INTEGER NOT NULL DEFAULT 0,
    phash_edge INTEGER NOT NULL DEFAULT 0,
    indexed_at REAL NOT NULL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_images_size ON images(file_size);
CREATE INDEX IF NOT EXISTS idx_images_hash ON images(content_hash);

CREATE TABLE IF NOT EXISTS dl_embeddings (
    image_id INTEGER NOT NULL,
    model_id TEXT NOT NULL,
    dim INTEGER NOT NULL,
    embedding BLOB NOT NULL,
    PRIMARY KEY (image_id, model_id),
    FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS matches (
    id_a INTEGER NOT NULL,
    id_b INTEGER NOT NULL,
    match_type TEXT NOT NULL,
    confidence REAL NOT NULL,
    verification_path TEXT NOT NULL,
    details_json TEXT NOT NULL,
    PRIMARY KEY (id_a, id_b),
    FOREIGN KEY (id_a) REFERENCES images(id) ON DELETE CASCADE,
    FOREIGN KEY (id_b) REFERENCES images(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS groups (
    group_id INTEGER PRIMARY KEY,
    primary_match_type TEXT NOT NULL,
    max_confidence REAL NOT NULL,
    min_confidence REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS group_members (
    group_id INTEGER NOT NULL,
    image_id INTEGER NOT NULL UNIQUE,
    recommended_keep INTEGER NOT NULL DEFAULT 0,
    best_match_type TEXT,
    best_confidence REAL NOT NULL DEFAULT 0.0,
    verification_path TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (group_id, image_id),
    FOREIGN KEY (group_id) REFERENCES groups(group_id) ON DELETE CASCADE,
    FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS review_flags (
    image_id INTEGER PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'unreviewed',
    updated_at REAL NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS image_ocr (
    image_id INTEGER NOT NULL,
    backend_id TEXT NOT NULL,
    detected_lang TEXT NOT NULL DEFAULT 'unknown',
    lang_confidence REAL NOT NULL DEFAULT 0.0,
    is_textless INTEGER NOT NULL DEFAULT 0,
    full_text TEXT NOT NULL DEFAULT '',
    boxes_json TEXT NOT NULL DEFAULT '[]',
    lang_scores_json TEXT NOT NULL DEFAULT '{}',
    script_counts_json TEXT NOT NULL DEFAULT '{}',
    text_box_count INTEGER NOT NULL DEFAULT 0,
    char_count INTEGER NOT NULL DEFAULT 0,
    word_count INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (image_id, backend_id),
    FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_image_ocr_lang ON image_ocr(detected_lang);
"""


def _row_to_image(row: sqlite3.Row) -> ImageRecord:
    return ImageRecord(
        id=int(row["id"]),
        path=str(row["path"]),
        file_size=int(row["file_size"]),
        mtime_ns=int(row["mtime_ns"]),
        content_hash=row["content_hash"],
        width=int(row["width"]),
        height=int(row["height"]),
        img_format=str(row["img_format"]),
        profile=ImageProfile(row["profile"]),
        is_monochrome=bool(row["is_monochrome"]),
        has_caption_bar=bool(row["has_caption_bar"]),
        caption_bar_top=int(row["caption_bar_top"]),
        caption_bar_bottom=int(row["caption_bar_bottom"]),
        entropy=float(row["entropy"]),
        phash_full=i64_to_u64(int(row["phash_full"])),
        dhash_full=i64_to_u64(int(row["dhash_full"])),
        phash_center=i64_to_u64(int(row["phash_center"])),
        phash_body=i64_to_u64(int(row["phash_body"])),
        phash_edge=i64_to_u64(int(row["phash_edge"])),
    )


def _row_to_ocr(row: sqlite3.Row) -> OCRResult:
    try:
        raw_boxes = json.loads(str(row["boxes_json"] or "[]"))
    except Exception:
        raw_boxes = []
    boxes: list[OCRBox] = []
    if isinstance(raw_boxes, list):
        for item in raw_boxes:
            if not isinstance(item, dict):
                continue
            raw_bbox = item.get("bbox")
            if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
                continue
            try:
                bbox = (
                    float(raw_bbox[0]),
                    float(raw_bbox[1]),
                    float(raw_bbox[2]),
                    float(raw_bbox[3]),
                )
                boxes.append(
                    OCRBox(
                        bbox=bbox,
                        text=str(item.get("text", "")),
                        confidence=float(item.get("confidence", 0.0)),
                        script=str(item.get("script", "")),
                    )
                )
            except (TypeError, ValueError):
                continue
    try:
        lang_scores = {
            str(k): float(v)
            for k, v in (json.loads(str(row["lang_scores_json"] or "{}")) or {}).items()
        }
    except Exception:
        lang_scores = {}
    try:
        script_counts = {
            str(k): int(v)
            for k, v in (json.loads(str(row["script_counts_json"] or "{}")) or {}).items()
        }
    except Exception:
        script_counts = {}
    return OCRResult(
        image_id=int(row["image_id"]),
        backend_id=str(row["backend_id"]),
        detected_lang=str(row["detected_lang"] or "unknown"),
        lang_confidence=float(row["lang_confidence"] or 0.0),
        is_textless=bool(row["is_textless"]),
        full_text=str(row["full_text"] or ""),
        boxes=boxes,
        lang_scores=lang_scores,
        script_counts=script_counts,
        text_box_count=int(row["text_box_count"] or 0),
        char_count=int(row["char_count"] or 0),
        word_count=int(row["word_count"] or 0),
        updated_at=float(row["updated_at"] or 0.0),
    )


def _primary_match_type(present_types: set[MatchType]) -> MatchType:
    if present_types == {MatchType.EXACT}:
        return MatchType.EXACT
    if MatchType.EDITED_TEXT in present_types:
        return MatchType.EDITED_TEXT
    if MatchType.SIMILAR_VARIANT in present_types:
        return MatchType.SIMILAR_VARIANT
    return MatchType.REENCODED


class DedupDB:
    """SQLite database manager for imgdedup scan state and review flags."""

    def __init__(self, db_path: Path | str, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.read_only = read_only
        if read_only:
            uri = f"file:{url_quote(str(self.db_path), safe='/')}?mode=ro"
            self.conn = sqlite3.connect(uri, uri=True, timeout=5.0)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA busy_timeout = 5000")
            self.conn.execute("PRAGMA query_only = ON")
            self._validate_existing_schema()
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.db_path), timeout=5.0)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA busy_timeout = 5000")
            self._validate_existing_schema()
            self.conn.executescript(SCHEMA_SQL)
            self.conn.execute("PRAGMA foreign_keys = ON")
            self.conn.execute("PRAGMA busy_timeout = 5000")
            ver = self.get_meta("schema_version")
            if ver is None or ver != SCHEMA_VERSION:
                self.set_meta("schema_version", SCHEMA_VERSION)

    def _has_table(self, name: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (name,),
        ).fetchone()
        return row is not None

    def _validate_existing_schema(self) -> None:
        if not self._has_table("meta"):
            return
        ver = self.get_meta("schema_version")
        if ver is not None and ver not in SUPPORTED_SCHEMA_VERSIONS:
            self.conn.close()
            raise RuntimeError(
                f"Unsupported imgdedup database schema_version={ver!r} (expected {SCHEMA_VERSION!r})."
            )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "DedupDB":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            (key, value),
        )
        self.conn.commit()

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default

    # ------------------------------------------------------------------
    # Image records & cache
    # ------------------------------------------------------------------
    def get_all_images_by_path(self) -> dict[str, ImageRecord]:
        rows = self.conn.execute("SELECT * FROM images").fetchall()
        return {str(r["path"]): _row_to_image(r) for r in rows}

    def get_image_by_path(self, path: str) -> ImageRecord | None:
        row = self.conn.execute("SELECT * FROM images WHERE path = ?", (path,)).fetchone()
        return _row_to_image(row) if row else None

    def get_image_by_id(self, image_id: int) -> ImageRecord | None:
        row = self.conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        return _row_to_image(row) if row else None

    def upsert_image(self, rec: ImageRecord) -> int:
        now = time.time()
        existing = self.conn.execute(
            "SELECT id, file_size, mtime_ns FROM images WHERE path = ?",
            (rec.path,),
        ).fetchone()
        cur = self.conn.execute(
            """
            INSERT INTO images (
                path, file_size, mtime_ns, content_hash, width, height, img_format,
                profile, is_monochrome, has_caption_bar, caption_bar_top, caption_bar_bottom,
                entropy, phash_full, dhash_full, phash_center, phash_body, phash_edge, indexed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                file_size=excluded.file_size,
                mtime_ns=excluded.mtime_ns,
                content_hash=excluded.content_hash,
                width=excluded.width,
                height=excluded.height,
                img_format=excluded.img_format,
                profile=excluded.profile,
                is_monochrome=excluded.is_monochrome,
                has_caption_bar=excluded.has_caption_bar,
                caption_bar_top=excluded.caption_bar_top,
                caption_bar_bottom=excluded.caption_bar_bottom,
                entropy=excluded.entropy,
                phash_full=excluded.phash_full,
                dhash_full=excluded.dhash_full,
                phash_center=excluded.phash_center,
                phash_body=excluded.phash_body,
                phash_edge=excluded.phash_edge,
                indexed_at=excluded.indexed_at
            """,
            (
                rec.path,
                rec.file_size,
                rec.mtime_ns,
                rec.content_hash,
                rec.width,
                rec.height,
                rec.img_format,
                rec.profile.value,
                int(rec.is_monochrome),
                int(rec.has_caption_bar),
                rec.caption_bar_top,
                rec.caption_bar_bottom,
                rec.entropy,
                u64_to_i64(rec.phash_full),
                u64_to_i64(rec.dhash_full),
                u64_to_i64(rec.phash_center),
                u64_to_i64(rec.phash_body),
                u64_to_i64(rec.phash_edge),
                now,
            ),
        )
        row = self.conn.execute("SELECT id FROM images WHERE path = ?", (rec.path,)).fetchone()
        img_id = int(row["id"]) if row else int(cur.lastrowid)
        # If an existing file at this path changed on disk, invalidate stale DL embeddings, OCR, and review flags
        if existing is not None and (
            int(existing["file_size"]) != rec.file_size
            or int(existing["mtime_ns"]) != rec.mtime_ns
        ):
            self.conn.execute("DELETE FROM dl_embeddings WHERE image_id = ?", (img_id,))
            self.conn.execute("DELETE FROM image_ocr WHERE image_id = ?", (img_id,))
            self.conn.execute("DELETE FROM review_flags WHERE image_id = ?", (img_id,))
        rec.id = img_id
        return img_id

    def update_content_hash(self, image_id: int, content_hash: str) -> None:
        self.conn.execute(
            "UPDATE images SET content_hash = ? WHERE id = ?",
            (content_hash, image_id),
        )

    def prune_missing_paths(self, active_paths: set[str]) -> int:
        """Remove DB rows for files that are no longer present in the current scan set."""
        existing = self.conn.execute("SELECT id, path FROM images").fetchall()
        to_delete = [int(r["id"]) for r in existing if str(r["path"]) not in active_paths]
        if not to_delete:
            return 0
        with self.conn:
            self.conn.executemany("DELETE FROM images WHERE id = ?", [(i,) for i in to_delete])
        return len(to_delete)

    def delete_image_record(self, image_id: int) -> None:
        """Remove an image record after file deletion/quarantine and refresh/clean affected groups."""
        grp_row = self.conn.execute(
            "SELECT group_id FROM group_members WHERE image_id = ?",
            (image_id,),
        ).fetchone()
        affected_gid = int(grp_row["group_id"]) if grp_row is not None else None

        with self.conn:
            self.conn.execute("DELETE FROM images WHERE id = ?", (image_id,))

            if affected_gid is not None:
                rem_rows = self.conn.execute(
                    "SELECT image_id FROM group_members WHERE group_id = ?",
                    (affected_gid,),
                ).fetchall()
                rem_ids = [int(r["image_id"]) for r in rem_rows]
                if len(rem_ids) < 2:
                    self.conn.execute("DELETE FROM groups WHERE group_id = ?", (affected_gid,))
                else:
                    pair_rows = self.conn.execute(
                        """
                        SELECT m.match_type, m.confidence
                        FROM matches m
                        JOIN group_members gma ON gma.image_id = m.id_a AND gma.group_id = ?
                        JOIN group_members gmb ON gmb.image_id = m.id_b AND gmb.group_id = ?
                        """,
                        (affected_gid, affected_gid),
                    ).fetchall()
                    # Recompute group metadata when remaining direct edges exist.
                    # If the deleted member was a star-graph hub (e.g. Stage 1 exact rep),
                    # keep the group intact as long as >= 2 members remain.
                    if pair_rows:
                        present_types = {MatchType(r["match_type"]) for r in pair_rows}
                        primary = _primary_match_type(present_types)
                        confs = [float(r["confidence"]) for r in pair_rows]
                        self.conn.execute(
                            """
                            UPDATE groups
                            SET primary_match_type = ?, max_confidence = ?, min_confidence = ?
                            WHERE group_id = ?
                            """,
                            (primary.value, max(confs), min(confs), affected_gid),
                        )

            # Safety sweep: clean up any group that now has fewer than 2 remaining members
            self.conn.execute(
                """
                DELETE FROM groups
                WHERE group_id IN (
                    SELECT g.group_id FROM groups g
                    LEFT JOIN group_members gm ON g.group_id = gm.group_id
                    GROUP BY g.group_id
                    HAVING COUNT(gm.image_id) < 2
                )
                """
            )

    def commit(self) -> None:
        self.conn.commit()

    # ------------------------------------------------------------------
    # DL Embeddings cache
    # ------------------------------------------------------------------
    def get_dl_embeddings(self, image_ids: list[int], model_id: str) -> dict[int, np.ndarray]:
        if not image_ids:
            return {}
        out: dict[int, np.ndarray] = {}
        # Chunk query to stay under SQLite parameter limit
        for i in range(0, len(image_ids), 500):
            chunk = image_ids[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.conn.execute(
                f"SELECT image_id, dim, embedding FROM dl_embeddings "
                f"WHERE model_id = ? AND image_id IN ({placeholders})",
                [model_id, *chunk],
            ).fetchall()
            for r in rows:
                vec = np.frombuffer(r["embedding"], dtype=np.float32).copy()
                if vec.size == int(r["dim"]):
                    out[int(r["image_id"])] = vec
        return out

    def upsert_dl_embedding(self, image_id: int, model_id: str, vec: np.ndarray) -> None:
        arr = np.asarray(vec, dtype=np.float32).ravel()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO dl_embeddings(image_id, model_id, dim, embedding)
            VALUES (?, ?, ?, ?)
            """,
            (image_id, model_id, int(arr.size), arr.tobytes()),
        )

    # ------------------------------------------------------------------
    # Matches & Groups
    # ------------------------------------------------------------------
    def replace_matches_and_groups(
        self,
        pairs: list[MatchPairRecord],
        groups: list[DuplicateGroup],
    ) -> None:
        """Replace scan matches and group assignments while preserving existing review_flags."""
        with self.conn:
            self.conn.execute("DELETE FROM matches")
            self.conn.execute("DELETE FROM group_members")
            self.conn.execute("DELETE FROM groups")

            self.conn.executemany(
                """
                INSERT OR REPLACE INTO matches(
                    id_a, id_b, match_type, confidence, verification_path, details_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        min(p.id_a, p.id_b),
                        max(p.id_a, p.id_b),
                        p.match_type.value,
                        float(p.confidence),
                        p.verification_path,
                        json.dumps(p.details, sort_keys=True),
                    )
                    for p in pairs
                ],
            )

            for grp in groups:
                self.conn.execute(
                    """
                    INSERT INTO groups(group_id, primary_match_type, max_confidence, min_confidence)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        grp.group_id,
                        grp.primary_match_type.value,
                        float(grp.max_confidence),
                        float(grp.min_confidence),
                    ),
                )
                for m in grp.members:
                    assert m.image.id is not None
                    self.conn.execute(
                        """
                        INSERT INTO group_members(
                            group_id, image_id, recommended_keep,
                            best_match_type, best_confidence, verification_path
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            grp.group_id,
                            m.image.id,
                            int(m.recommended_keep),
                            m.best_match_type.value if m.best_match_type else None,
                            float(m.best_confidence),
                            m.verification_path,
                        ),
                    )

    # ------------------------------------------------------------------
    # OCR Cache
    # ------------------------------------------------------------------
    def save_ocr_result(self, result: OCRResult, *, commit: bool = True) -> None:
        if result.image_id is None:
            raise ValueError("OCRResult.image_id must be set before saving")
        now = result.updated_at if result.updated_at > 0 else time.time()
        boxes_payload = [
            {
                "bbox": [float(v) for v in b.bbox],
                "text": b.text,
                "confidence": float(b.confidence),
                "script": b.script,
            }
            for b in result.boxes
        ]
        self.conn.execute(
            """
            INSERT INTO image_ocr (
                image_id, backend_id, detected_lang, lang_confidence, is_textless,
                full_text, boxes_json, lang_scores_json, script_counts_json,
                text_box_count, char_count, word_count, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(image_id, backend_id) DO UPDATE SET
                detected_lang=excluded.detected_lang,
                lang_confidence=excluded.lang_confidence,
                is_textless=excluded.is_textless,
                full_text=excluded.full_text,
                boxes_json=excluded.boxes_json,
                lang_scores_json=excluded.lang_scores_json,
                script_counts_json=excluded.script_counts_json,
                text_box_count=excluded.text_box_count,
                char_count=excluded.char_count,
                word_count=excluded.word_count,
                updated_at=excluded.updated_at
            """,
            (
                int(result.image_id),
                result.backend_id,
                result.detected_lang,
                float(result.lang_confidence),
                int(bool(result.is_textless)),
                result.full_text,
                json.dumps(boxes_payload, ensure_ascii=False),
                json.dumps(result.lang_scores, ensure_ascii=False),
                json.dumps(result.script_counts, ensure_ascii=False),
                int(result.text_box_count),
                int(result.char_count),
                int(result.word_count),
                float(now),
            ),
        )
        if commit:
            self.conn.commit()

    def get_ocr_result(
        self,
        image_id: int,
        backend_id: str | None = None,
    ) -> OCRResult | None:
        if not self._has_table("image_ocr"):
            return None
        if backend_id is not None:
            row = self.conn.execute(
                "SELECT * FROM image_ocr WHERE image_id = ? AND backend_id = ?",
                (image_id, backend_id),
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT * FROM image_ocr WHERE image_id = ? ORDER BY updated_at DESC LIMIT 1",
                (image_id,),
            ).fetchone()
        return _row_to_ocr(row) if row else None

    def get_ocr_results_for_ids(
        self,
        image_ids: list[int],
        backend_id: str | None = None,
    ) -> dict[int, OCRResult]:
        if not image_ids or not self._has_table("image_ocr"):
            return {}
        out: dict[int, OCRResult] = {}
        # Chunk IN queries safely below SQLite parameter limit
        chunk_size = 500
        for start in range(0, len(image_ids), chunk_size):
            chunk = image_ids[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            if backend_id is not None:
                rows = self.conn.execute(
                    f"SELECT * FROM image_ocr WHERE backend_id = ? AND image_id IN ({placeholders})",
                    (backend_id, *chunk),
                ).fetchall()
                for r in rows:
                    res = _row_to_ocr(r)
                    assert res.image_id is not None
                    out[res.image_id] = res
            else:
                rows = self.conn.execute(
                    f"SELECT * FROM image_ocr WHERE image_id IN ({placeholders}) ORDER BY updated_at DESC",
                    tuple(chunk),
                ).fetchall()
                for r in rows:
                    img_id = int(r["image_id"])
                    if img_id not in out:
                        out[img_id] = _row_to_ocr(r)
        return out

    def get_latest_ocr_map(self) -> dict[int, OCRResult]:
        """Load the most recently updated OCR result per image."""
        if not self._has_table("image_ocr"):
            return {}
        rows = self.conn.execute(
            "SELECT * FROM image_ocr ORDER BY updated_at DESC"
        ).fetchall()
        out: dict[int, OCRResult] = {}
        for r in rows:
            img_id = int(r["image_id"])
            if img_id not in out:
                out[img_id] = _row_to_ocr(r)
        return out

    def get_groups(
        self,
        *,
        match_type: MatchType | None = None,
        only_unreviewed: bool = False,
        only_flagged_delete: bool = False,
    ) -> list[DuplicateGroup]:
        """Load duplicate groups with members, review flags, OCR cache, and pairwise match metadata."""
        grp_rows = self.conn.execute(
            "SELECT * FROM groups ORDER BY group_id ASC"
        ).fetchall()
        if not grp_rows:
            return []

        member_rows = self.conn.execute(
            """
            SELECT gm.group_id, gm.recommended_keep, gm.best_match_type,
                   gm.best_confidence, gm.verification_path,
                   COALESCE(rf.status, 'unreviewed') AS review_status,
                   COALESCE(rf.note, '') AS review_note,
                   i.*
            FROM group_members gm
            JOIN images i ON i.id = gm.image_id
            LEFT JOIN review_flags rf ON rf.image_id = gm.image_id
            ORDER BY gm.group_id ASC, i.width * i.height DESC, i.file_size DESC, i.path ASC
            """
        ).fetchall()

        member_ids = [int(r["id"]) for r in member_rows]
        ocr_map = self.get_ocr_results_for_ids(member_ids)

        members_by_group: dict[int, list[GroupMember]] = {}
        group_by_img: dict[int, int] = {}
        for r in member_rows:
            gid = int(r["group_id"])
            img = _row_to_image(r)
            assert img.id is not None
            group_by_img[img.id] = gid
            bmt = MatchType(r["best_match_type"]) if r["best_match_type"] else None
            members_by_group.setdefault(gid, []).append(
                GroupMember(
                    image=img,
                    status=ReviewStatus(r["review_status"]),
                    recommended_keep=bool(r["recommended_keep"]),
                    best_match_type=bmt,
                    best_confidence=float(r["best_confidence"]),
                    verification_path=str(r["verification_path"]),
                    flag_note=str(r["review_note"] or ""),
                    ocr=ocr_map.get(img.id),
                )
            )

        pair_rows = self.conn.execute("SELECT * FROM matches").fetchall()
        pairs_by_group: dict[int, list[MatchPairRecord]] = {}
        for r in pair_rows:
            id_a = int(r["id_a"])
            id_b = int(r["id_b"])
            gid = group_by_img.get(id_a)
            if gid is not None and gid == group_by_img.get(id_b):
                pairs_by_group.setdefault(gid, []).append(
                    MatchPairRecord(
                        id_a=id_a,
                        id_b=id_b,
                        match_type=MatchType(r["match_type"]),
                        confidence=float(r["confidence"]),
                        verification_path=str(r["verification_path"]),
                        details=json.loads(r["details_json"]),
                    )
                )

        groups: list[DuplicateGroup] = []
        for r in grp_rows:
            gid = int(r["group_id"])
            members = members_by_group.get(gid, [])
            if len(members) < 2:
                continue
            grp = DuplicateGroup(
                group_id=gid,
                primary_match_type=MatchType(r["primary_match_type"]),
                max_confidence=float(r["max_confidence"]),
                min_confidence=float(r["min_confidence"]),
                members=members,
                pairs=pairs_by_group.get(gid, []),
            )
            if match_type is not None:
                has_type = grp.primary_match_type == match_type or any(
                    p.match_type == match_type for p in grp.pairs
                )
                if not has_type:
                    continue
            if only_unreviewed and not grp.has_unreviewed:
                continue
            if only_flagged_delete and grp.flagged_for_delete_count == 0:
                continue
            groups.append(grp)

        return groups

    # ------------------------------------------------------------------
    # Review Flags (Flag-first, delete-later workflow)
    # ------------------------------------------------------------------
    def set_flag(self, image_id: int, status: ReviewStatus, note: str = "") -> None:
        now = time.time()
        if status == ReviewStatus.UNREVIEWED:
            self.conn.execute("DELETE FROM review_flags WHERE image_id = ?", (image_id,))
        else:
            self.conn.execute(
                """
                INSERT INTO review_flags(image_id, status, updated_at, note)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(image_id) DO UPDATE SET
                    status=excluded.status,
                    updated_at=excluded.updated_at,
                    note=excluded.note
                """,
                (image_id, status.value, now, note),
            )
        self.conn.commit()

    def set_group_status(self, group_id: int, status: ReviewStatus) -> int:
        rows = self.conn.execute(
            "SELECT image_id FROM group_members WHERE group_id = ?",
            (group_id,),
        ).fetchall()
        now = time.time()
        with self.conn:
            for r in rows:
                img_id = int(r["image_id"])
                if status == ReviewStatus.UNREVIEWED:
                    self.conn.execute("DELETE FROM review_flags WHERE image_id = ?", (img_id,))
                else:
                    self.conn.execute(
                        """
                        INSERT INTO review_flags(image_id, status, updated_at, note)
                        VALUES (?, ?, ?, '')
                        ON CONFLICT(image_id) DO UPDATE SET
                            status=excluded.status,
                            updated_at=excluded.updated_at
                        """,
                        (img_id, status.value, now),
                    )
        return len(rows)

    def _apply_exact_flags_by_buckets(
        self,
        buckets: dict[tuple[int, str], list[tuple[int, str, str]]],
    ) -> tuple[int, int]:
        """Flag non-kept exact copies in `(group_id, content_hash)` buckets atomically.

        Respects existing KEEP and DISMISSED flags: never downgrades KEEP or DISMISSED to DELETE.
        Returns `(kept_count, flagged_delete_count)`.
        """
        now = time.time()
        kept = 0
        flagged = 0
        to_upsert: list[tuple[int, str, float, str]] = []

        for entries in buckets.values():
            if len(entries) < 2:
                continue
            explicit_keeps = [e for e in entries if e[2] == ReviewStatus.KEEP.value]
            eligible = [
                e
                for e in entries
                if e[2] not in (ReviewStatus.KEEP.value, ReviewStatus.DISMISSED.value)
            ]

            if explicit_keeps:
                # Preserve all user-chosen KEEP files; only flag remaining eligible copies DELETE
                kept += len(explicit_keeps)
                for img_id, _, _ in eligible:
                    to_upsert.append((img_id, ReviewStatus.DELETE.value, now, "auto-exact-duplicate"))
                    flagged += 1
            else:
                # No explicit KEEP: preserve DISMISSED files untouched and keep shortest eligible path
                if len(eligible) < 2:
                    continue
                ordered = sorted(
                    eligible,
                    key=lambda e: (1 if e[2] == ReviewStatus.DELETE.value else 0, len(e[1]), e[1]),
                )
                keeper_id = ordered[0][0]
                to_upsert.append((keeper_id, ReviewStatus.KEEP.value, now, "auto-exact-keeper"))
                kept += 1
                for img_id, _, _ in ordered[1:]:
                    to_upsert.append((img_id, ReviewStatus.DELETE.value, now, "auto-exact-duplicate"))
                    flagged += 1

        if to_upsert:
            with self.conn:
                self.conn.executemany(
                    """
                    INSERT INTO review_flags(image_id, status, updated_at, note)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(image_id) DO UPDATE SET
                        status=excluded.status,
                        updated_at=excluded.updated_at,
                        note=excluded.note
                    """,
                    to_upsert,
                )
        return kept, flagged

    def flag_exact_duplicates_in_group(self, group_id: int) -> tuple[int, int]:
        """Flag non-kept exact copies in a single group for deletion (never deletes directly).

        Respects existing KEEP and DISMISSED review flags.
        Returns (kept_count, flagged_delete_count).
        """
        rows = self.conn.execute(
            """
            SELECT i.id, i.path, i.content_hash,
                   COALESCE(rf.status, 'unreviewed') AS review_status
            FROM group_members gm
            JOIN images i ON i.id = gm.image_id
            LEFT JOIN review_flags rf ON rf.image_id = gm.image_id
            WHERE gm.group_id = ? AND i.content_hash IS NOT NULL AND i.content_hash != ''
            """,
            (group_id,),
        ).fetchall()
        buckets: dict[tuple[int, str], list[tuple[int, str, str]]] = {}
        for r in rows:
            buckets.setdefault((group_id, str(r["content_hash"])), []).append(
                (int(r["id"]), str(r["path"]), str(r["review_status"]))
            )
        return self._apply_exact_flags_by_buckets(buckets)

    def flag_all_exact_duplicates(self) -> tuple[int, int]:
        """Flag non-kept exact copies across all groups in a single SQL pass and single transaction."""
        rows = self.conn.execute(
            """
            SELECT gm.group_id, i.id, i.path, i.content_hash,
                   COALESCE(rf.status, 'unreviewed') AS review_status
            FROM group_members gm
            JOIN images i ON i.id = gm.image_id
            LEFT JOIN review_flags rf ON rf.image_id = gm.image_id
            WHERE i.content_hash IS NOT NULL AND i.content_hash != ''
            """
        ).fetchall()
        buckets: dict[tuple[int, str], list[tuple[int, str, str]]] = {}
        for r in rows:
            buckets.setdefault((int(r["group_id"]), str(r["content_hash"])), []).append(
                (int(r["id"]), str(r["path"]), str(r["review_status"]))
            )
        return self._apply_exact_flags_by_buckets(buckets)

    def apply_flag_decisions(
        self,
        decisions: list[tuple[int, ReviewStatus, str]],
    ) -> tuple[int, int]:
        """Atomically apply auto-flag `(image_id, status, note)` decisions.

        Safety invariant: NEVER overwrites existing KEEP or DISMISSED flags.
        Returns `(kept_applied, delete_applied)`.
        """
        if not decisions:
            return 0, 0

        ids = sorted({int(img_id) for img_id, _, _ in decisions})
        existing: dict[int, str] = {}
        chunk_size = 500
        for start in range(0, len(ids), chunk_size):
            chunk = ids[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.conn.execute(
                f"SELECT image_id, status FROM review_flags WHERE image_id IN ({placeholders})",
                tuple(chunk),
            ).fetchall()
            for r in rows:
                existing[int(r["image_id"])] = str(r["status"])

        now = time.time()
        to_upsert: list[tuple[int, str, float, str]] = []
        kept = 0
        deleted = 0
        seen: set[int] = set()
        for img_id, status, note in decisions:
            img_id = int(img_id)
            if img_id in seen:
                continue
            seen.add(img_id)
            if status == ReviewStatus.UNREVIEWED:
                continue
            cur = existing.get(img_id, ReviewStatus.UNREVIEWED.value)
            if cur in (ReviewStatus.KEEP.value, ReviewStatus.DISMISSED.value):
                # Never overwrite manual or prior KEEP / DISMISSED choices
                continue
            to_upsert.append((img_id, status.value, now, note))
            if status == ReviewStatus.KEEP:
                kept += 1
            elif status == ReviewStatus.DELETE:
                deleted += 1

        if to_upsert:
            with self.conn:
                self.conn.executemany(
                    """
                    INSERT INTO review_flags(image_id, status, updated_at, note)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(image_id) DO UPDATE SET
                        status=excluded.status,
                        updated_at=excluded.updated_at,
                        note=excluded.note
                    """,
                    to_upsert,
                )
        return kept, deleted

    def get_flagged_for_deletion(self) -> list[tuple[int, GroupMember]]:
        """Return list of (group_id, GroupMember) for all images flagged DELETE."""
        flagged: list[tuple[int, GroupMember]] = []
        for grp in self.get_groups():
            for m in grp.members:
                if m.status == ReviewStatus.DELETE:
                    flagged.append((grp.group_id, m))
        return flagged

    def get_summary(self) -> dict[str, Any]:
        total_images = int(self.conn.execute("SELECT COUNT(*) FROM images").fetchone()[0])
        groups = self.get_groups()
        by_type: dict[str, int] = {t.value: 0 for t in MatchType}
        status_counts: dict[str, int] = {s.value: 0 for s in ReviewStatus}
        reclaimable_bytes = 0
        ocr_lang_counts: dict[str, int] = {}

        for g in groups:
            by_type[g.primary_match_type.value] = by_type.get(g.primary_match_type.value, 0) + 1
            for m in g.members:
                status_counts[m.status.value] = status_counts.get(m.status.value, 0) + 1
                if m.status == ReviewStatus.DELETE:
                    reclaimable_bytes += m.image.file_size
                if m.ocr is not None:
                    lbl = "textless" if m.ocr.is_textless else (m.ocr.detected_lang or "unknown")
                    ocr_lang_counts[lbl] = ocr_lang_counts.get(lbl, 0) + 1

        ocr_cached_images = 0
        if self._has_table("image_ocr"):
            ocr_cached_images = int(
                self.conn.execute("SELECT COUNT(DISTINCT image_id) FROM image_ocr").fetchone()[0]
            )

        return {
            "db_path": str(self.db_path),
            "total_images": total_images,
            "total_groups": len(groups),
            "groups_by_type": by_type,
            "member_status_counts": status_counts,
            "flagged_delete_bytes": reclaimable_bytes,
            "last_scan_roots": json.loads(self.get_meta("last_scan_roots", "[]") or "[]"),
            "last_dl_backend": self.get_meta("last_dl_backend", "off"),
            "last_ocr_backend": self.get_meta("last_ocr_backend", "off"),
            "ocr_cached_images": ocr_cached_images,
            "ocr_lang_counts": ocr_lang_counts,
        }

    def backup_to(self, dest_path: Path | str) -> Path:
        """Write an atomic, self-contained SQLite snapshot using SQLite online backup.

        The exported file can be passed directly back via `--db <dest_path>`.
        """
        dest = Path(dest_path).expanduser().resolve()
        if dest.exists() and dest.is_dir():
            raise IsADirectoryError(f"Export destination is a directory: {dest}")
        if dest == self.db_path or (
            dest.exists() and self.db_path.exists() and os.path.samefile(dest, self.db_path)
        ):
            if not self.read_only:
                self.conn.commit()
            return dest

        dest.parent.mkdir(parents=True, exist_ok=True)
        if not self.read_only:
            self.conn.commit()

        fd, tmp_str = tempfile.mkstemp(
            dir=str(dest.parent),
            prefix=f".{dest.name}.",
            suffix=".tmp",
        )
        os.close(fd)
        tmp_path = Path(tmp_str)
        dst_conn: sqlite3.Connection | None = None
        try:
            dst_conn = sqlite3.connect(str(tmp_path))
            self.conn.backup(dst_conn)
            dst_conn.execute("PRAGMA journal_mode = DELETE")
            dst_conn.commit()
            dst_conn.close()
            dst_conn = None
            os.replace(tmp_path, dest)
            for suffix in ("-wal", "-shm"):
                for base in (dest, tmp_path):
                    sidecar = Path(f"{base}{suffix}")
                    if sidecar.exists() or sidecar.is_symlink():
                        try:
                            sidecar.unlink()
                        except OSError:
                            pass
        except BaseException:
            if dst_conn is not None:
                try:
                    dst_conn.close()
                except Exception:
                    pass
            for suffix in ("", "-wal", "-shm"):
                p = Path(f"{tmp_path}{suffix}")
                if p.exists() or p.is_symlink():
                    try:
                        p.unlink()
                    except OSError:
                        pass
            raise
        return dest

    def export_dict(self) -> dict[str, Any]:
        """Serialize the full scan and review state to a JSON-compatible dictionary."""
        groups = self.get_groups()
        summary = self.get_summary()
        return {
            "schema_version": SCHEMA_VERSION,
            "summary": summary,
            "groups": [
                {
                    "group_id": g.group_id,
                    "primary_match_type": g.primary_match_type.value,
                    "max_confidence": g.max_confidence,
                    "min_confidence": g.min_confidence,
                    "members": [
                        {
                            "image_id": m.image.id,
                            "path": m.image.path,
                            "file_size": m.image.file_size,
                            "width": m.image.width,
                            "height": m.image.height,
                            "format": m.image.img_format,
                            "profile": m.image.profile.value,
                            "has_caption_bar": m.image.has_caption_bar,
                            "content_hash": m.image.content_hash,
                            "status": m.status.value,
                            "flag_note": m.flag_note,
                            "best_match_type": (
                                m.best_match_type.value if m.best_match_type else None
                            ),
                            "best_confidence": m.best_confidence,
                            "verification_path": m.verification_path,
                            "ocr": (
                                {
                                    "backend_id": m.ocr.backend_id,
                                    "detected_lang": m.ocr.detected_lang,
                                    "lang_confidence": m.ocr.lang_confidence,
                                    "is_textless": m.ocr.is_textless,
                                    "short_badge": m.ocr.short_badge,
                                    "text_box_count": m.ocr.text_box_count,
                                    "char_count": m.ocr.char_count,
                                    "word_count": m.ocr.word_count,
                                    "lang_scores": m.ocr.lang_scores,
                                    "script_counts": m.ocr.script_counts,
                                    "full_text": m.ocr.full_text,
                                }
                                if m.ocr is not None
                                else None
                            ),
                        }
                        for m in g.members
                    ],
                    "pairs": [
                        {
                            "id_a": p.id_a,
                            "id_b": p.id_b,
                            "match_type": p.match_type.value,
                            "confidence": p.confidence,
                            "verification_path": p.verification_path,
                            "details": p.details,
                        }
                        for p in g.pairs
                    ],
                }
                for g in groups
            ],
        }
