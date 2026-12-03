"""Tests for OCR engines, Language ID, diff-aware language policy, CLI, and TUI."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from imgdedup.cli import ScanQuality, _resolve_ocr_preset, app
from imgdedup.db import DedupDB, SCHEMA_VERSION
from imgdedup.hayai_ocr import _naflex_target_size, select_patch_budget
from imgdedup.models import (
    DuplicateGroup,
    GroupMember,
    ImageProfile,
    ImageRecord,
    MatchPairRecord,
    MatchType,
    OCRBox,
    OCRMode,
    OCRResult,
    ReviewStatus,
)
from imgdedup.ocr import (
    BEST_GPU_OCR_MODEL,
    BEST_OCR_MODEL,
    DEFAULT_OCR_MODEL,
    classify_boxes,
    count_scripts,
    detect_box_script,
    normalize_comic_text,
    validate_ocr_model,
)
from imgdedup.pipeline import run_ocr_on_groups
from imgdedup.policy import (
    evaluate_group_language_policy,
    evaluate_language_policy,
    parse_prefer_langs,
)
from imgdedup.preview import ImageProtocol
from imgdedup.tui import ReviewApp


def _make_record(
    img_id: int,
    path: Path,
    *,
    width: int = 800,
    height: int = 1200,
    file_size: int = 200_000,
    fmt: str = "PNG",
    content_hash: str | None = None,
) -> ImageRecord:
    return ImageRecord(
        id=img_id,
        path=str(path),
        file_size=file_size,
        mtime_ns=1_000_000,
        content_hash=content_hash,
        width=width,
        height=height,
        img_format=fmt,
        profile=ImageProfile.MANGA,
    )


def _make_ocr(
    image_id: int,
    *,
    lang: str,
    conf: float = 0.96,
    is_textless: bool = False,
    text: str = "",
    boxes: list[OCRBox] | None = None,
    backend_id: str = "rapidocr:rapidocr-mobile",
) -> OCRResult:
    return OCRResult(
        image_id=image_id,
        backend_id=backend_id,
        detected_lang="none" if is_textless else lang,
        lang_confidence=conf,
        is_textless=is_textless,
        full_text=text,
        boxes=boxes or [],
        lang_scores={("none" if is_textless else lang): conf},
        script_counts=count_scripts(text),
        text_box_count=len(boxes) if boxes is not None else (0 if is_textless else 1),
        char_count=len(text),
        word_count=len(text.split()) if text else 0,
        updated_at=100.0,
    )


# ---------------------------------------------------------------------------
# 1. Hayai NaFlex Preprocessing Math (matches upstream & Koharu benchmarks)
# ---------------------------------------------------------------------------
def test_hayai_naflex_patch_budget_and_target_size() -> None:
    assert _naflex_target_size(1024, 1024, 256) == (256, 256)
    assert _naflex_target_size(120, 900, 256) == (96, 672)
    assert _naflex_target_size(32, 32, 256) == (128, 128)
    assert _naflex_target_size(4, 4, 256) == (128, 128)

    crops = [
        (32, 32, 128, 128, 128),
        (150, 50, 128, 288, 96),
        (200, 60, 192, 384, 128),
        (64, 180, 192, 128, 368),
        (60, 200, 256, 144, 448),
        (300, 80, 256, 480, 128),
        (1024, 1024, 384, 304, 304),
        (400, 100, 384, 608, 160),
        (2000, 2000, 384, 304, 304),
        (120, 900, 512, 128, 960),
        (900, 120, 512, 960, 128),
        (700, 300, 512, 544, 240),
    ]
    for h, w, exp_budget, exp_h, exp_w in crops:
        picked = select_patch_budget(h, w)
        assert picked == exp_budget, f"{h}x{w}: got {picked}"
        assert _naflex_target_size(h, w, picked) == (exp_h, exp_w), f"{h}x{w}"


# ---------------------------------------------------------------------------
# 2. Script Counting, Comic Normalization & Offline/Online Language ID
# ---------------------------------------------------------------------------
def test_language_id_scripts_comic_english_and_textless() -> None:
    assert normalize_comic_text("NOOOOOO!! WHAT ARE YOU DOING?!") == "no what are you doing"
    assert detect_box_script("対策委員会です!") == "japanese"
    assert detect_box_script("HELLO WORLD") == "latin"
    assert detect_box_script("잠깐만 기다려") == "korean"

    # English ALL-CAPS comic dialogue (offline builtin LID)
    en_boxes = [
        OCRBox((0.1, 0.1, 0.4, 0.3), "WAIT A SECOND! DON'T GO!", 0.95, "latin"),
        OCRBox((0.5, 0.4, 0.9, 0.6), "WHAT ARE YOU THINKING RIGHT NOW?!", 0.92, "latin"),
    ]
    lang, conf, textless, *_ = classify_boxes(en_boxes, use_fasttext=False)
    assert lang == "en"
    assert conf >= 0.80
    assert not textless

    # Japanese manga dialogue
    ja_boxes = [
        OCRBox((0.1, 0.1, 0.3, 0.5), "ちょっと待ってください！", 0.97, "japanese"),
        OCRBox((0.6, 0.2, 0.8, 0.6), "対策委員会です!", 0.99, "japanese"),
    ]
    lang, conf, textless, *_ = classify_boxes(ja_boxes, use_fasttext=False)
    assert lang == "ja"
    assert conf >= 0.90
    assert not textless

    # Korean Hangul
    ko_boxes = [OCRBox((0.1, 0.1, 0.4, 0.3), "잠깐만 기다려 주세요!", 0.95, "korean")]
    lang, conf, textless, *_ = classify_boxes(ko_boxes, use_fasttext=False)
    assert lang == "ko"
    assert conf >= 0.90

    # Spanish Latin manga dialogue (must NOT be misclassified as English!)
    es_boxes = [
        OCRBox((0.1, 0.1, 0.5, 0.3), "¡ESPERA UN MOMENTO! ¿QUÉ ESTÁS HACIENDO AQUÍ?", 0.95, "latin"),
        OCRBox((0.5, 0.4, 0.9, 0.6), "NO PUEDO CREER QUE ESTO SEA REAL", 0.93, "latin"),
    ]
    lang, conf, textless, *_ = classify_boxes(es_boxes, use_fasttext=False)
    assert lang == "es"
    assert conf >= 0.75

    # Short 1-2 kanji-only SFX should cap confidence below 0.75 (ambiguous JA vs ZH)
    short_han = [OCRBox((0.2, 0.2, 0.3, 0.3), "怒", 0.90, "cjk")]
    lang, conf, textless, *_ = classify_boxes(short_han, use_fasttext=False)
    assert conf < 0.75 or textless

    # Clean textless page (0 boxes)
    lang, conf, textless, *_ = classify_boxes([], use_fasttext=False)
    assert lang == "none"
    assert textless is True
    assert conf >= 0.90

    # Mixed bilingual page (substantial Latin + Japanese)
    mixed_boxes = [
        OCRBox((0.1, 0.1, 0.5, 0.4), "WAIT A SECOND! WHAT ARE YOU DOING HERE?!", 0.95, "latin"),
        OCRBox((0.5, 0.5, 0.9, 0.8), "ちょっと待ってください！対策委員会です！", 0.95, "japanese"),
    ]
    lang, conf, textless, *_ = classify_boxes(mixed_boxes, use_fasttext=False)
    assert lang == "mixed"
    assert not textless


# ---------------------------------------------------------------------------
# 3. DB Schema Migration (v1 -> v2), OCR Cache & Invalidation
# ---------------------------------------------------------------------------
def test_db_ocr_cache_invalidation_and_v1_migration(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1.db"
    # Create a minimal schema_version=1 database without image_ocr
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta(key, value) VALUES ('schema_version', '1');
        CREATE TABLE images (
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
        CREATE TABLE dl_embeddings (image_id INTEGER NOT NULL, model_id TEXT NOT NULL, dim INTEGER NOT NULL, embedding BLOB NOT NULL, PRIMARY KEY (image_id, model_id));
        CREATE TABLE matches (id_a INTEGER NOT NULL, id_b INTEGER NOT NULL, match_type TEXT NOT NULL, confidence REAL NOT NULL, verification_path TEXT NOT NULL, details_json TEXT NOT NULL, PRIMARY KEY (id_a, id_b));
        CREATE TABLE groups (group_id INTEGER PRIMARY KEY, primary_match_type TEXT NOT NULL, max_confidence REAL NOT NULL, min_confidence REAL NOT NULL);
        CREATE TABLE group_members (group_id INTEGER NOT NULL, image_id INTEGER NOT NULL UNIQUE, recommended_keep INTEGER NOT NULL DEFAULT 0, best_match_type TEXT, best_confidence REAL NOT NULL DEFAULT 0.0, verification_path TEXT NOT NULL DEFAULT '', PRIMARY KEY (group_id, image_id));
        CREATE TABLE review_flags (image_id INTEGER PRIMARY KEY, status TEXT NOT NULL DEFAULT 'unreviewed', updated_at REAL NOT NULL, note TEXT NOT NULL DEFAULT '');
        """
    )
    conn.commit()
    conn.close()

    # Read-only open on v1 DB must succeed gracefully
    with DedupDB(db_path, read_only=True) as ro:
        assert ro.get_summary()["ocr_cached_images"] == 0
        assert ro.get_groups() == []

    # Read-write open migrates seamlessly to SCHEMA_VERSION=2 and creates image_ocr
    with DedupDB(db_path) as rw:
        assert rw.get_meta("schema_version") == SCHEMA_VERSION
        img_path = tmp_path / "p1.png"
        rec = _make_record(0, img_path, file_size=100)
        rec.id = None
        img_id = rw.upsert_image(rec)

        ocr_res = _make_ocr(
            img_id,
            lang="en",
            conf=0.95,
            text="WAIT A SECOND",
            boxes=[OCRBox((0.1, 0.2, 0.5, 0.4), "WAIT A SECOND", 0.95, "latin")],
        )
        rw.save_ocr_result(ocr_res)
        loaded = rw.get_ocr_result(img_id, "rapidocr:rapidocr-mobile")
        assert loaded is not None
        assert loaded.detected_lang == "en"
        assert len(loaded.boxes) == 1
        assert loaded.short_badge == "EN 95%"

        # Modifying file_size/mtime_ns must invalidate cached OCR row
        rec2 = _make_record(0, img_path, file_size=200)
        rec2.id = None
        rw.upsert_image(rec2)
        assert rw.get_ocr_result(img_id) is None


# ---------------------------------------------------------------------------
# 4. Diff-Aware Weighting & Language-Preference Policy Rules
# ---------------------------------------------------------------------------
def test_diff_aware_ocr_weighting_ignores_unchanged_background_sign(tmp_path: Path) -> None:
    """An unchanged English sign ('CAFE OPEN NOW') on a Japanese page must not override changed JP speech bubbles."""
    base = np.full((360, 260, 3), 240, dtype=np.uint8)
    pil_a = Image.fromarray(base)
    draw_a = ImageDraw.Draw(pil_a)
    # Shared background grid & sign box at top (identical in both images)
    for y in range(10, 350, 28):
        draw_a.line([(10, y), (250, y)], fill=(180, 180, 180), width=1)
    for x in range(10, 250, 28):
        draw_a.line([(x, 10), (x, 350)], fill=(180, 180, 180), width=1)
    draw_a.rectangle([20, 15, 240, 65], fill=(40, 40, 40), outline=(10, 10, 10), width=2)
    draw_a.rectangle([30, 140, 230, 310], fill=(255, 255, 255), outline=(0, 0, 0), width=3)

    pil_b = pil_a.copy()
    draw_b = ImageDraw.Draw(pil_b)

    # Different strokes inside the speech bubble [30..230, 140..310]
    for k in range(5):
        draw_a.line([(50, 165 + k * 25), (210, 165 + k * 25)], fill=(15, 15, 15), width=4)
    for k in range(5):
        draw_b.line([(70 + k * 30, 160), (70 + k * 30, 290)], fill=(15, 15, 15), width=4)

    pa = tmp_path / "page_en.png"
    pb = tmp_path / "page_ja.png"
    pil_a.save(pa)
    pil_b.save(pb)

    rec_a = _make_record(1, pa, width=260, height=360)
    rec_b = _make_record(2, pb, width=260, height=360)

    # Whole-page OCR on page_ja has a huge unchanged English background sign at the top
    # plus Japanese dialogue in the center speech bubble -> whole-page looks mixed/EN,
    # while diff-aware weighting focuses on the center speech bubble and identifies JA!
    sign_box = OCRBox((0.08, 0.04, 0.92, 0.18), "WELCOME TO THE GRAND COFFEE CAFE OPEN ALL DAY", 0.98, "latin")
    en_bubble = OCRBox((0.15, 0.42, 0.85, 0.82), "WAIT A SECOND! DON'T LEAVE WITHOUT ME!", 0.96, "latin")
    ja_bubble = OCRBox((0.15, 0.42, 0.85, 0.82), "ちょっと待ってください！行かないで！", 0.96, "japanese")

    ocr_a = _make_ocr(1, lang="en", conf=0.96, text=en_bubble.text, boxes=[sign_box, en_bubble])
    ocr_b = _make_ocr(2, lang="mixed", conf=0.45, text=sign_box.text + "\n" + ja_bubble.text, boxes=[sign_box, ja_bubble])

    grp = DuplicateGroup(
        group_id=1,
        primary_match_type=MatchType.EDITED_TEXT,
        max_confidence=0.92,
        min_confidence=0.92,
        members=[
            GroupMember(image=rec_a, ocr=ocr_a, best_match_type=MatchType.EDITED_TEXT, best_confidence=0.92),
            GroupMember(image=rec_b, ocr=ocr_b, best_match_type=MatchType.EDITED_TEXT, best_confidence=0.92),
        ],
        pairs=[
            MatchPairRecord(id_a=1, id_b=2, match_type=MatchType.EDITED_TEXT, confidence=0.92, verification_path="cpu", details={})
        ],
    )

    res = evaluate_group_language_policy(
        grp,
        prefer_langs=["en"],
        min_confidence=0.75,
        use_diff_weighting=True,
        use_fasttext=False,
    )
    by_id = {d.image_id: d for d in res.decisions}
    assert 1 in by_id and by_id[1].status == ReviewStatus.KEEP
    assert 2 in by_id and by_id[2].status == ReviewStatus.DELETE
    assert "diff-weighted" in by_id[2].note
    assert by_id[2].detected_lang == "ja"


def test_policy_smart_split_reencode_vs_different_english_translations(tmp_path: Path) -> None:
    # Case 1: Same English translation (PNG + JPEG re-encode) + Japanese raw
    r_en_png = _make_record(1, tmp_path / "en_hq.png", width=1600, height=2400, file_size=500_000, fmt="PNG")
    r_en_jpg = _make_record(2, tmp_path / "en_lq.jpg", width=1000, height=1500, file_size=120_000, fmt="JPEG")
    r_ja = _make_record(3, tmp_path / "raw_ja.png", width=1600, height=2400, file_size=500_000, fmt="PNG")

    grp_same = DuplicateGroup(
        group_id=1,
        primary_match_type=MatchType.EDITED_TEXT,
        max_confidence=0.95,
        min_confidence=0.90,
        members=[
            GroupMember(image=r_en_png, ocr=_make_ocr(1, lang="en", conf=0.96, text="WAIT A SECOND! DON'T GO!")),
            GroupMember(image=r_en_jpg, ocr=_make_ocr(2, lang="en", conf=0.95, text="WAIT A SECOND! DON'T GO!")),
            GroupMember(image=r_ja, ocr=_make_ocr(3, lang="ja", conf=0.98, text="ちょっと待ってください！")),
        ],
        pairs=[
            MatchPairRecord(1, 2, MatchType.REENCODED, 0.98, "cpu", {}),
            MatchPairRecord(1, 3, MatchType.EDITED_TEXT, 0.91, "cpu", {}),
        ],
    )
    res_same = evaluate_group_language_policy(
        grp_same, prefer_langs=["en"], use_diff_weighting=False, use_fasttext=False
    )
    dec_same = {d.image_id: d.status for d in res_same.decisions}
    assert dec_same == {1: ReviewStatus.KEEP, 2: ReviewStatus.DELETE, 3: ReviewStatus.DELETE}
    assert res_same.distinct_preferred_translations == 1

    # Case 2: Two genuinely DIFFERENT English translations (EDITED_TEXT, different dialogue) + Japanese raw
    r_tl1 = _make_record(11, tmp_path / "official_en.png", fmt="PNG")
    r_tl2 = _make_record(12, tmp_path / "fanscan_en.png", fmt="PNG")
    r_raw = _make_record(13, tmp_path / "raw_ja.png", fmt="PNG")

    grp_diff = DuplicateGroup(
        group_id=2,
        primary_match_type=MatchType.EDITED_TEXT,
        max_confidence=0.93,
        min_confidence=0.90,
        members=[
            GroupMember(image=r_tl1, ocr=_make_ocr(11, lang="en", conf=0.96, text="HOLD EVERYTHING! WE NEED TO RETREAT IMMEDIATELY!")),
            GroupMember(image=r_tl2, ocr=_make_ocr(12, lang="en", conf=0.95, text="STOP RIGHT THERE! FALL BACK AT ONCE BEFORE THEY ARRIVE!")),
            GroupMember(image=r_raw, ocr=_make_ocr(13, lang="ja", conf=0.98, text="止まれ！すぐに撤退するぞ！")),
        ],
        pairs=[
            MatchPairRecord(11, 12, MatchType.EDITED_TEXT, 0.92, "cpu", {}),
            MatchPairRecord(11, 13, MatchType.EDITED_TEXT, 0.90, "cpu", {}),
        ],
    )
    res_diff = evaluate_group_language_policy(
        grp_diff, prefer_langs=["en"], use_diff_weighting=False, use_fasttext=False
    )
    dec_diff = {d.image_id: d.status for d in res_diff.decisions}
    # Japanese raw is flagged DELETE; both distinct English translations remain UNREVIEWED!
    assert dec_diff == {13: ReviewStatus.DELETE}
    assert res_diff.distinct_preferred_translations == 2


def test_policy_textless_and_fallback_priority_and_manual_keep_protection(tmp_path: Path) -> None:
    r_en = _make_record(1, tmp_path / "en.png")
    r_clean = _make_record(2, tmp_path / "clean.png")
    grp_tl = DuplicateGroup(
        group_id=1,
        primary_match_type=MatchType.EDITED_TEXT,
        max_confidence=0.92,
        min_confidence=0.92,
        members=[
            GroupMember(image=r_en, ocr=_make_ocr(1, lang="en", conf=0.95, text="HELLO THERE FRIEND")),
            GroupMember(image=r_clean, ocr=_make_ocr(2, lang="none", conf=0.98, is_textless=True)),
        ],
    )

    # Default: textless stays UNREVIEWED
    res_keep_tl = evaluate_group_language_policy(
        grp_tl, prefer_langs=["en"], drop_textless=False, use_diff_weighting=False
    )
    assert res_keep_tl.decisions == []
    assert res_keep_tl.textless_left_unreviewed == 1

    # Opt-in --drop-textless: flags clean version DELETE and EN version KEEP
    res_drop_tl = evaluate_group_language_policy(
        grp_tl, prefer_langs=["en"], drop_textless=True, use_diff_weighting=False
    )
    assert {d.image_id: d.status for d in res_drop_tl.decisions} == {
        1: ReviewStatus.KEEP,
        2: ReviewStatus.DELETE,
    }

    # Priority list fallback: --prefer-lang en,ja on [ja, zh] picks ja!
    r_ja = _make_record(3, tmp_path / "ja.png")
    r_zh = _make_record(4, tmp_path / "zh.png")
    grp_fb = DuplicateGroup(
        group_id=2,
        primary_match_type=MatchType.EDITED_TEXT,
        max_confidence=0.92,
        min_confidence=0.92,
        members=[
            GroupMember(image=r_ja, ocr=_make_ocr(3, lang="ja", conf=0.97, text="こんにちは世界")),
            GroupMember(image=r_zh, ocr=_make_ocr(4, lang="zh", conf=0.95, text="你好世界请多关照")),
        ],
    )
    res_en_only = evaluate_group_language_policy(
        grp_fb, prefer_langs=["en"], use_diff_weighting=False
    )
    assert res_en_only.decisions == []  # Never deletes when no preferred language exists

    res_en_ja = evaluate_group_language_policy(
        grp_fb, prefer_langs=["en", "ja"], use_diff_weighting=False
    )
    assert {d.image_id: d.status for d in res_en_ja.decisions} == {
        3: ReviewStatus.KEEP,
        4: ReviewStatus.DELETE,
    }

    # DB invariant: apply_flag_decisions NEVER overwrites manual KEEP or DISMISSED
    with DedupDB(tmp_path / "guard.db") as db:
        r1 = _make_record(0, tmp_path / "a.png")
        r1.id = None
        r2 = _make_record(0, tmp_path / "b.png")
        r2.id = None
        id1 = db.upsert_image(r1)
        id2 = db.upsert_image(r2)
        db.set_flag(id1, ReviewStatus.KEEP, note="manual")
        db.set_flag(id2, ReviewStatus.DISMISSED, note="manual-skip")
        kept, deleted = db.apply_flag_decisions(
            [
                (id1, ReviewStatus.DELETE, "auto:should-not-overwrite"),
                (id2, ReviewStatus.DELETE, "auto:should-not-overwrite"),
            ]
        )
        assert kept == 0 and deleted == 0
        row1 = db.conn.execute("SELECT status FROM review_flags WHERE image_id = ?", (id1,)).fetchone()
        row2 = db.conn.execute("SELECT status FROM review_flags WHERE image_id = ?", (id2,)).fetchone()
        assert row1["status"] == "keep"
        assert row2["status"] == "dismissed"


# ---------------------------------------------------------------------------
# 5. Preset Resolution, Lazy Group-Only OCR, CLI & TUI Integration
# ---------------------------------------------------------------------------
def test_ocr_presets_and_validation() -> None:
    assert _resolve_ocr_preset(ScanQuality.FAST) == (OCRMode.OFF, DEFAULT_OCR_MODEL)
    assert _resolve_ocr_preset(ScanQuality.BALANCED) == (OCRMode.AUTO, DEFAULT_OCR_MODEL)
    assert _resolve_ocr_preset(ScanQuality.BEST) == (OCRMode.AUTO, BEST_OCR_MODEL)
    assert _resolve_ocr_preset(ScanQuality.BEST_GPU) == (OCRMode.AUTO, BEST_GPU_OCR_MODEL)
    assert _resolve_ocr_preset(ScanQuality.FAST, ocr=OCRMode.ALWAYS, ocr_model="hayai-v2.7") == (
        OCRMode.ALWAYS,
        "hayai-v2.7",
    )
    assert parse_prefer_langs("EN, ja, en") == ["en", "ja"]
    with pytest.raises(ValueError):
        parse_prefer_langs("none")
    with pytest.raises(ValueError):
        validate_ocr_model("nonexistent-model")


def test_lazy_group_only_ocr_and_cli_flag_dry_run_and_models_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "state.db"
    p_en = tmp_path / "en.png"
    p_ja = tmp_path / "ja.png"
    p_dup_en = tmp_path / "en_copy.png"
    p_solo = tmp_path / "standalone.png"
    for p in (p_en, p_ja, p_dup_en, p_solo):
        Image.new("RGB", (64, 64), (200, 200, 200)).save(p)

    with DedupDB(db_path) as db:
        id_en = db.upsert_image(_make_record(0, p_en, content_hash="b3:same_en"))
        id_dup = db.upsert_image(_make_record(0, p_dup_en, content_hash="b3:same_en"))
        id_ja = db.upsert_image(_make_record(0, p_ja, content_hash="b3:ja_hash"))
        id_solo = db.upsert_image(_make_record(0, p_solo, content_hash="b3:solo"))

        pairs = [
            MatchPairRecord(id_en, id_dup, MatchType.EXACT, 1.0, "exact_hash", {}),
            MatchPairRecord(id_en, id_ja, MatchType.EDITED_TEXT, 0.92, "cpu", {}),
        ]
        grp = DuplicateGroup(
            group_id=1,
            primary_match_type=MatchType.EDITED_TEXT,
            max_confidence=1.0,
            min_confidence=0.92,
            members=[
                GroupMember(image=db.get_image_by_id(id_en), best_match_type=MatchType.EDITED_TEXT, best_confidence=0.92),  # type: ignore[arg-type]
                GroupMember(image=db.get_image_by_id(id_dup), best_match_type=MatchType.EXACT, best_confidence=1.0),  # type: ignore[arg-type]
                GroupMember(image=db.get_image_by_id(id_ja), best_match_type=MatchType.EDITED_TEXT, best_confidence=0.92),  # type: ignore[arg-type]
            ],
            pairs=pairs,
        )
        db.replace_matches_and_groups(pairs, [grp])

        # Mock OCR backend so test runs identically in default CPU-only shell
        analyzed_paths: list[str] = []

        class _FakeEngine:
            def __init__(self, *, model: str = DEFAULT_OCR_MODEL, device: str = "auto", **kw):
                self.model = model
                self.backend_id = f"rapidocr:{model}"
                self.display_backend = f"rapidocr:{model}@cpu"

            def load(self) -> None:
                pass

            def unload(self) -> None:
                pass

            def analyze_image(self, path: Path | str, *, image_id: int | None = None) -> OCRResult:
                analyzed_paths.append(str(path))
                if "ja" in Path(path).name:
                    return _make_ocr(image_id or 0, lang="ja", conf=0.97, text="ちょっと待って！")
                return _make_ocr(image_id or 0, lang="en", conf=0.96, text="WAIT A SECOND! DON'T GO!")

        monkeypatch.setattr("imgdedup.pipeline.ocr_backend_status", lambda m, d: (True, "mock"))
        monkeypatch.setattr("imgdedup.pipeline.OCREngine", _FakeEngine)

        backend, processed, cached, failed = run_ocr_on_groups(
            db, ocr_mode=OCRMode.AUTO, ocr_model="rapidocr-mobile"
        )
        assert backend == "rapidocr:rapidocr-mobile@cpu"
        # p_en and p_dup_en share content_hash -> only 2 unique files analyzed, standalone never touched!
        assert processed == 2
        assert failed == 0
        assert str(p_solo) not in analyzed_paths
        assert db.get_ocr_result(id_solo) is None
        # Exact copy received propagated OCR cache
        assert db.get_ocr_result(id_dup) is not None
        assert db.get_ocr_result(id_dup).detected_lang == "en"  # type: ignore[union-attr]

    runner = CliRunner()

    # 1) CLI models --json exposes ocr_curated and preserves existing keys
    res_models = runner.invoke(app, ["models", "--json"])
    assert res_models.exit_code == 0, res_models.output
    m_data = json.loads(res_models.output)
    assert "curated" in m_data and "ocr_curated" in m_data
    ocr_names = [m["name"] for m in m_data["ocr_curated"]]
    assert DEFAULT_OCR_MODEL in ocr_names
    assert BEST_OCR_MODEL in ocr_names
    assert BEST_GPU_OCR_MODEL in ocr_names

    # 2) CLI flag --prefer-lang en --dry-run does not mutate DB
    res_dry = runner.invoke(
        app, ["--db", str(db_path), "flag", "--prefer-lang", "en", "--dry-run", "--no-diff-weight"]
    )
    assert res_dry.exit_code == 0, res_dry.output
    assert "Dry-run summary" in res_dry.output
    with DedupDB(db_path, read_only=True) as ro:
        assert ro.get_summary()["member_status_counts"]["delete"] == 0

    # 3) CLI flag --prefer-lang en applies flags atomically
    res_flag = runner.invoke(
        app, ["--db", str(db_path), "flag", "--prefer-lang", "en", "--no-diff-weight"]
    )
    assert res_flag.exit_code == 0, res_flag.output
    with DedupDB(db_path, read_only=True) as ro:
        sc = ro.get_summary()["member_status_counts"]
        assert sc["keep"] == 1
        assert sc["delete"] == 2

    # 4) CLI list --json includes OCR metadata and flag_note
    res_list = runner.invoke(app, ["--db", str(db_path), "list", "--json"])
    assert res_list.exit_code == 0, res_list.output
    groups_json = json.loads(res_list.output)
    assert len(groups_json) == 1
    assert any(m["ocr"] and m["ocr"]["detected_lang"] == "ja" for m in groups_json[0]["members"])
    assert any("auto:lang=" in m["flag_note"] for m in groups_json[0]["members"])

    # 5) CLI status displays OCR section
    res_status = runner.invoke(app, ["--db", str(db_path), "status"])
    assert res_status.exit_code == 0, res_status.output
    assert "Last OCR backend" in res_status.output


def test_tui_displays_ocr_badges_textless_and_details(tmp_path: Path) -> None:
    db_path = tmp_path / "tui_ocr.db"
    p_en = tmp_path / "en.png"
    p_clean = tmp_path / "clean.png"
    Image.new("RGB", (80, 80), (100, 120, 140)).save(p_en)
    Image.new("RGB", (80, 80), (100, 120, 140)).save(p_clean)

    with DedupDB(db_path) as db:
        id_en = db.upsert_image(_make_record(0, p_en))
        id_cl = db.upsert_image(_make_record(0, p_clean))
        db.save_ocr_result(_make_ocr(id_en, lang="en", conf=0.96, text="WAIT A SECOND!"))
        db.save_ocr_result(_make_ocr(id_cl, lang="none", conf=0.98, is_textless=True))
        db.set_flag(id_en, ReviewStatus.KEEP, note="auto:lang=en (preferred)")
        pairs = [MatchPairRecord(id_en, id_cl, MatchType.EDITED_TEXT, 0.91, "cpu", {})]
        grp = DuplicateGroup(
            group_id=1,
            primary_match_type=MatchType.EDITED_TEXT,
            max_confidence=0.91,
            min_confidence=0.91,
            members=[
                GroupMember(image=db.get_image_by_id(id_en), best_match_type=MatchType.EDITED_TEXT, best_confidence=0.91),  # type: ignore[arg-type]
                GroupMember(image=db.get_image_by_id(id_cl), best_match_type=MatchType.EDITED_TEXT, best_confidence=0.91),  # type: ignore[arg-type]
            ],
            pairs=pairs,
        )
        db.replace_matches_and_groups(pairs, [grp])

    async def _run_tui() -> None:
        tui = ReviewApp(db_path, protocol=ImageProtocol.HALFBLOCK, async_preview=False)
        async with tui.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            # Member table has Lang cells showing EN 96% and TEXTLESS
            mtable = tui.query_one("#members-table")
            assert str(mtable.get_cell(str(id_en), "lang")) == "EN 96%"
            assert str(mtable.get_cell(str(id_cl), "lang")) == "TEXTLESS"

            # Preview header includes [EN 96%] and [TEXTLESS]
            header_txt = str(tui.query_one("#preview-header").render())
            assert "[EN 96%]" in header_txt
            assert "[TEXTLESS]" in header_txt

            # Switch to Details view ('v' twice: side-by-side -> diff -> details)
            await pilot.press("v", "v")
            await pilot.pause()
            body_txt = str(tui.query_one("#preview-body").render())
            assert "WAIT A SECOND!" in body_txt
            assert "OCR: TEXTLESS" in body_txt
            assert "auto:lang=en" in body_txt

    asyncio.run(_run_tui())


def test_cli_hides_completion_flags_but_serves_shell_completions() -> None:
    runner = CliRunner()

    # --install-completion / --show-completion must not appear in --help and must be rejected
    res_help = runner.invoke(app, ["--help"])
    assert res_help.exit_code == 0, res_help.output
    assert "--install-completion" not in res_help.output
    assert "--show-completion" not in res_help.output

    res_bad = runner.invoke(app, ["--install-completion"])
    assert res_bad.exit_code != 0

    # Runtime shell completion hooks must still work for bash, zsh, and fish
    for sh in ("source_bash", "source_zsh", "source_fish"):
        res_src = runner.invoke(app, [], env={"_IMGDEDUP_COMPLETE": sh})
        assert res_src.exit_code == 0, f"{sh}: {res_src.output}"
        assert "imgdedup" in res_src.output

    res_bash = runner.invoke(
        app,
        [],
        env={
            "_IMGDEDUP_COMPLETE": "complete_bash",
            "COMP_WORDS": "imgdedup sc",
            "COMP_CWORD": "1",
        },
    )
    assert res_bash.exit_code == 0
    assert "scan" in res_bash.output

    res_zsh = runner.invoke(
        app,
        [],
        env={
            "_IMGDEDUP_COMPLETE": "complete_zsh",
            "_TYPER_COMPLETE_ARGS": "imgdedup sc",
        },
    )
    assert res_zsh.exit_code == 0
    assert "scan" in res_zsh.output

    res_fish = runner.invoke(
        app,
        [],
        env={
            "_IMGDEDUP_COMPLETE": "complete_fish",
            "_TYPER_COMPLETE_FISH_ACTION": "get-args",
            "_TYPER_COMPLETE_ARGS": "imgdedup sc",
        },
    )
    assert res_fish.exit_code == 0
    assert "scan" in res_fish.output


def test_download_verified_file_mirror_fallback_sha256_and_atomic(
    tmp_path: Path, monkeypatch
) -> None:
    import hashlib
    import imgdedup.ocr as ocr_mod

    payload = b"valid-onnx-model-bytes-1234567890"
    good_sha = hashlib.sha256(payload).hexdigest()
    target = tmp_path / "models" / "det.onnx"

    calls: list[str] = []

    class _FakeResp:
        def __init__(self, body: bytes, status_ok: bool = True) -> None:
            self._body = body
            self._ok = status_ok
            self.headers = {"Content-Length": str(len(body))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            if not self._ok:
                raise OSError("502 Bad Gateway")

        def iter_content(self, chunk_size: int = 8192):
            for i in range(0, len(self._body), chunk_size):
                yield self._body[i : i + chunk_size]

    class _FakeRequests:
        @staticmethod
        def get(url: str, **kwargs):
            calls.append(url)
            if "bad-sha" in url:
                return _FakeResp(b"corrupted-payload", status_ok=True)
            if "fail-mirror" in url:
                return _FakeResp(b"", status_ok=False)
            return _FakeResp(payload, status_ok=True)

    monkeypatch.setitem(__import__("sys").modules, "requests", _FakeRequests)
    monkeypatch.setattr(ocr_mod.time, "sleep", lambda _s: None)

    # Primary returns corrupt SHA, secondary fails HTTP, tertiary succeeds
    out = ocr_mod._download_verified_file(
        ["https://bad-sha.example/m.onnx", "https://fail-mirror.example/m.onnx", "https://good.example/m.onnx"],
        target,
        expected_sha256=good_sha,
        attempts_per_url=2,
    )
    assert out == target
    assert target.read_bytes() == payload
    # No leftover .part files
    assert list(target.parent.glob("*.part")) == []

    # Second call with valid cached file must skip network completely
    calls_before = len(calls)
    out2 = ocr_mod._download_verified_file(
        ["https://good.example/m.onnx"],
        target,
        expected_sha256=good_sha,
        attempts_per_url=1,
    )
    assert out2 == target
    assert len(calls) == calls_before

    # All-failing sources raise RuntimeError and never create target or leave .part files
    target_bad = tmp_path / "models" / "missing.onnx"
    with pytest.raises(RuntimeError, match="Failed to download missing.onnx"):
        ocr_mod._download_verified_file(
            ["https://bad-sha.example/m.onnx"],
            target_bad,
            expected_sha256=good_sha,
            attempts_per_url=1,
        )
    assert not target_bad.exists()
    assert list(target_bad.parent.glob("*.part")) == []


def test_all_curated_rapidocr_params_resolve_valid_urls(tmp_path: Path, monkeypatch) -> None:
    from imgdedup.ocr import CURATED_OCR_MODELS, OCREngine, has_rapidocr

    if not has_rapidocr():
        pytest.skip("rapidocr not installed in this environment")

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / ".cache"))

    from rapidocr.inference_engine.base import FileInfo, InferSession
    from rapidocr.utils.typings import TaskType

    for info in CURATED_OCR_MODELS:
        eng = OCREngine(model=info.name)
        params = eng._rapidocr_params(det_only=(info.backend == "hayai"))
        for prefix, task_type in (("Det", TaskType.DET), ("Cls", TaskType.CLS), ("Rec", TaskType.REC)):
            res = InferSession.get_model_url(
                FileInfo(
                    engine_type=params[f"{prefix}.engine_type"],
                    ocr_version=params[f"{prefix}.ocr_version"],
                    task_type=task_type,
                    lang_type=params[f"{prefix}.lang_type"],
                    model_type=params[f"{prefix}.model_type"],
                )
            )
            assert res.get("model_dir"), f"{info.name} {prefix} missing model_dir"
            assert res.get("SHA256"), f"{info.name} {prefix} missing SHA256"
