"""Core data models for imgdedup."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MatchType(str, Enum):
    EXACT = "exact"
    REENCODED = "reencoded"
    EDITED_TEXT = "edited_text"
    SIMILAR_VARIANT = "similar_variant"


class ReviewStatus(str, Enum):
    UNREVIEWED = "unreviewed"
    KEEP = "keep"
    DELETE = "delete"
    DISMISSED = "dismissed"


class ImageProfile(str, Enum):
    MEME = "meme"
    MANGA = "manga"
    PHOTO = "photo"
    SCREENSHOT = "screenshot"


class ScanProfile(str, Enum):
    AUTO = "auto"
    MEME = "meme"
    MANGA = "manga"
    GENERAL = "general"


class DLMode(str, Enum):
    OFF = "off"
    AUTO = "auto"
    ALWAYS = "always"


class OCRMode(str, Enum):
    OFF = "off"
    AUTO = "auto"
    ALWAYS = "always"


@dataclass(slots=True)
class OCRBox:
    """Single detected text region with normalized [0..1] bounding box."""

    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2) in [0.0, 1.0]
    text: str
    confidence: float = 1.0
    script: str = ""


@dataclass(slots=True)
class OCRResult:
    """Cached OCR + language identification result for a single image."""

    image_id: int | None
    backend_id: str
    detected_lang: str = "unknown"  # ISO-639-1 ('en', 'ja', ...) or 'none' | 'mixed' | 'unknown'
    lang_confidence: float = 0.0
    is_textless: bool = False
    full_text: str = ""
    boxes: list[OCRBox] = field(default_factory=list)
    lang_scores: dict[str, float] = field(default_factory=dict)
    script_counts: dict[str, int] = field(default_factory=dict)
    text_box_count: int = 0
    char_count: int = 0
    word_count: int = 0
    updated_at: float = 0.0

    @property
    def short_badge(self) -> str:
        """Compact label for tables and headers (e.g. 'EN 96%', 'JA 99%', 'TEXTLESS')."""
        if self.is_textless or self.detected_lang == "none":
            return "TEXTLESS"
        lang = (self.detected_lang or "unknown").upper()
        if lang in ("UNKNOWN", "MIXED"):
            return lang
        pct = int(round(max(0.0, min(1.0, self.lang_confidence)) * 100))
        return f"{lang} {pct}%"


@dataclass(slots=True)
class ImageRecord:
    id: int | None
    path: str
    file_size: int
    mtime_ns: int
    content_hash: str | None = None
    width: int = 0
    height: int = 0
    img_format: str = ""
    profile: ImageProfile = ImageProfile.PHOTO
    is_monochrome: bool = False
    has_caption_bar: bool = False
    caption_bar_top: int = 0
    caption_bar_bottom: int = 0
    entropy: float = 0.0
    # 64-bit unsigned integer perceptual hashes (stored as signed int64 in SQLite)
    phash_full: int = 0
    dhash_full: int = 0
    phash_center: int = 0
    phash_body: int = 0
    phash_edge: int = 0

    @property
    def pixel_count(self) -> int:
        return self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        return (self.width / self.height) if self.height > 0 else 1.0


@dataclass(slots=True)
class CandidatePair:
    id_a: int
    id_b: int
    source: str
    min_hamming: int | None = None
    dl_similarity: float | None = None
    reasons: list[str] = field(default_factory=list)


@dataclass(slots=True)
class VerificationResult:
    id_a: int
    id_b: int
    is_match: bool
    ambiguous: bool = False
    match_type: MatchType | None = None
    confidence: float = 0.0
    verification_path: str = "cpu"
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MatchPairRecord:
    id_a: int
    id_b: int
    match_type: MatchType
    confidence: float
    verification_path: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GroupMember:
    image: ImageRecord
    status: ReviewStatus = ReviewStatus.UNREVIEWED
    recommended_keep: bool = False
    best_match_type: MatchType | None = None
    best_confidence: float = 0.0
    verification_path: str = ""
    flag_note: str = ""
    ocr: OCRResult | None = None


@dataclass(slots=True)
class DuplicateGroup:
    group_id: int
    primary_match_type: MatchType
    max_confidence: float
    min_confidence: float
    members: list[GroupMember] = field(default_factory=list)
    pairs: list[MatchPairRecord] = field(default_factory=list)

    @property
    def has_unreviewed(self) -> bool:
        return any(m.status == ReviewStatus.UNREVIEWED for m in self.members)

    @property
    def flagged_for_delete_count(self) -> int:
        return sum(1 for m in self.members if m.status == ReviewStatus.DELETE)


@dataclass(slots=True)
class ScanStats:
    total_files: int = 0
    cached_files: int = 0
    indexed_files: int = 0
    failed_files: int = 0
    exact_pairs: int = 0
    candidate_pairs: int = 0
    cpu_verified_pairs: int = 0
    dl_escalated_pairs: int = 0
    dl_confirmed_pairs: int = 0
    dl_recall_candidates: int = 0
    total_groups: int = 0
    dl_backend_used: str = "off"
    ocr_backend_used: str = "off"
    ocr_images_processed: int = 0
    ocr_images_cached: int = 0
    ocr_images_failed: int = 0
    auto_flagged_keep: int = 0
    auto_flagged_delete: int = 0
    auto_flagged_groups: int = 0
    auto_skipped_ambiguous_groups: int = 0
    elapsed_seconds: float = 0.0
