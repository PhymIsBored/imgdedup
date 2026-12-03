"""Diff-aware language-preference auto-flagging policy engine."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Sequence

import numpy as np

from imgdedup.io_utils import load_image_rgb
from imgdedup.models import DuplicateGroup, GroupMember, MatchType, ReviewStatus
from imgdedup.ocr import classify_boxes, normalize_comic_text
from imgdedup.verify_cpu import compute_pair_diff_masks

_LOSSLESS_FORMATS = frozenset({"PNG", "JXL", "TIFF", "TIF", "BMP", "WEBP"})
_LANG_CODE_RE = re.compile(r"^[a-z]{2,3}$")
_RESERVED_LANG_TOKENS = frozenset({"none", "unknown", "mixed", "textless", "off", "auto"})


def parse_prefer_langs(raw: str | Sequence[str]) -> list[str]:
    """Parse a comma-separated language priority list (e.g. 'en' or 'en,ja')."""
    tokens: list[str] = []
    if isinstance(raw, str):
        parts = raw.split(",")
    else:
        parts = []
        for item in raw:
            parts.extend(str(item).split(","))

    seen: set[str] = set()
    for p in parts:
        code = p.strip().lower()
        if not code:
            continue
        if code in _RESERVED_LANG_TOKENS or not _LANG_CODE_RE.match(code):
            raise ValueError(
                f"Invalid language code {code!r} in --prefer-lang. "
                "Use comma-separated ISO 639-1 codes such as 'en' or 'en,ja'."
            )
        if code not in seen:
            seen.add(code)
            tokens.append(code)
    if not tokens:
        raise ValueError("--prefer-lang must specify at least one language code (e.g. 'en').")
    return tokens


@dataclass(slots=True)
class MemberLangEval:
    member: GroupMember
    lang: str
    confidence: float
    is_textless: bool
    diff_weighted: bool
    compare_text: str


@dataclass(slots=True)
class FlagDecision:
    group_id: int
    image_id: int
    path: str
    status: ReviewStatus
    note: str
    detected_lang: str
    confidence: float


@dataclass(slots=True)
class GroupPolicyResult:
    group_id: int
    target_lang: str | None
    decisions: list[FlagDecision] = field(default_factory=list)
    skipped_reason: str = ""
    ambiguous_members: int = 0
    distinct_preferred_translations: int = 0
    textless_left_unreviewed: int = 0


@dataclass(slots=True)
class PolicyEvaluation:
    prefer_langs: list[str]
    min_confidence: float
    drop_textless: bool
    group_results: list[GroupPolicyResult] = field(default_factory=list)

    @property
    def all_decisions(self) -> list[FlagDecision]:
        out: list[FlagDecision] = []
        for gr in self.group_results:
            out.extend(gr.decisions)
        return out

    @property
    def groups_with_flags(self) -> int:
        return sum(1 for gr in self.group_results if gr.decisions)

    @property
    def groups_skipped(self) -> int:
        return sum(1 for gr in self.group_results if not gr.decisions)

    @property
    def keep_count(self) -> int:
        return sum(1 for d in self.all_decisions if d.status == ReviewStatus.KEEP)

    @property
    def delete_count(self) -> int:
        return sum(1 for d in self.all_decisions if d.status == ReviewStatus.DELETE)


def _quality_keep_key(m: GroupMember) -> tuple[int, int, int, int, str]:
    """Deterministic best-copy sort key within a same-translation bucket (smallest tuple wins)."""
    is_lossless = 0 if m.image.img_format.upper() in _LOSSLESS_FORMATS else 1
    is_del = 1 if m.status == ReviewStatus.DELETE else 0
    return (is_del, is_lossless, -m.image.pixel_count, -m.image.file_size, m.image.path)


def _texts_same_translation(text_a: str, text_b: str) -> bool:
    """Heuristic check whether two OCR transcriptions represent the same translation."""
    na = normalize_comic_text(text_a) if text_a else ""
    nb = normalize_comic_text(text_b) if text_b else ""

    # Fallback for non-Latin scripts where normalize_comic_text strips characters
    if not na and not nb:
        sa = "".join(ch for ch in text_a if not ch.isspace())
        sb = "".join(ch for ch in text_b if not ch.isspace())
        if len(sa) < 4 or len(sb) < 4:
            return False
        return SequenceMatcher(None, sa, sb).ratio() >= 0.78

    if len(na) < 6 or len(nb) < 6:
        return False

    toks_a = set(na.split())
    toks_b = set(nb.split())
    if toks_a and toks_b:
        jaccard = len(toks_a & toks_b) / max(len(toks_a | toks_b), 1)
        if jaccard >= 0.62:
            return True

    ratio = SequenceMatcher(None, na, nb).ratio()
    return ratio >= 0.78


def _box_diff_overlap(bbox: tuple[float, float, float, float], mask: np.ndarray) -> float:
    """Fraction of pixels inside normalized `bbox` marked True in boolean `mask`."""
    h, w = mask.shape[:2]
    x1 = max(0, min(w - 1, int(round(bbox[0] * w))))
    y1 = max(0, min(h - 1, int(round(bbox[1] * h))))
    x2 = max(x1 + 1, min(w, int(round(bbox[2] * w))))
    y2 = max(y1 + 1, min(h, int(round(bbox[3] * h))))
    region = mask[y1:y2, x1:x2]
    if region.size == 0:
        return 0.0
    return float(region.mean())


def _compute_group_diff_masks(
    group: DuplicateGroup,
    *,
    allow_rotation: bool = False,
) -> dict[int, np.ndarray]:
    """Compute unioned changed-region masks per member for `edited_text` / `similar_variant` pairs."""
    member_by_id = {m.image.id: m for m in group.members if m.image.id is not None}
    relevant_pairs = [
        p
        for p in group.pairs
        if p.match_type in (MatchType.EDITED_TEXT, MatchType.SIMILAR_VARIANT)
        and p.id_a in member_by_id
        and p.id_b in member_by_id
    ]
    if not relevant_pairs:
        return {}

    # Cap pairs in huge groups to avoid O(N^2) image loads
    relevant_pairs = relevant_pairs[:24]
    rgb_cache: dict[int, np.ndarray | None] = {}

    def _get_rgb(img_id: int) -> np.ndarray | None:
        if img_id in rgb_cache:
            return rgb_cache[img_id]
        m = member_by_id[img_id]
        p = Path(m.image.path)
        if not p.is_file():
            rgb_cache[img_id] = None
            return None
        try:
            rgb, _, _, _ = load_image_rgb(p, max_dim=384)
            rgb_cache[img_id] = rgb
            return rgb
        except Exception:
            rgb_cache[img_id] = None
            return None

    union_masks: dict[int, np.ndarray] = {}
    for pair in relevant_pairs:
        ma = member_by_id[pair.id_a]
        mb = member_by_id[pair.id_b]
        # Skip pair if neither image has OCR boxes to weight
        if (ma.ocr is None or not ma.ocr.boxes) and (mb.ocr is None or not mb.ocr.boxes):
            continue
        rgb_a = _get_rgb(pair.id_a)
        rgb_b = _get_rgb(pair.id_b)
        if rgb_a is None or rgb_b is None:
            continue
        try:
            mask_a, mask_b = compute_pair_diff_masks(
                rgb_a, rgb_b, allow_rotation=allow_rotation
            )
        except Exception:
            continue

        for img_id, mask in ((pair.id_a, mask_a), (pair.id_b, mask_b)):
            if img_id not in union_masks:
                union_masks[img_id] = mask
            else:
                prev = union_masks[img_id]
                if prev.shape == mask.shape:
                    union_masks[img_id] = prev | mask
                else:
                    import cv2

                    resized = (
                        cv2.resize(
                            mask.astype(np.uint8),
                            (prev.shape[1], prev.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        )
                        > 0
                    )
                    union_masks[img_id] = prev | resized

    return union_masks


def _evaluate_member_lang(
    member: GroupMember,
    diff_mask: np.ndarray | None,
    *,
    use_fasttext: bool = True,
) -> MemberLangEval | None:
    """Compute effective (optionally diff-weighted) language evaluation for one member."""
    ocr = member.ocr
    if ocr is None:
        return None

    if diff_mask is not None and ocr.boxes and not ocr.is_textless:
        overlaps = [_box_diff_overlap(b.bbox, diff_mask) for b in ocr.boxes]
        hot_boxes = [b for b, ov in zip(ocr.boxes, overlaps) if ov >= 0.10]
        hot_chars = sum(len((b.text or "").strip()) for b in hot_boxes)
        if hot_boxes and hot_chars >= 3:
            weights = [1.0 if ov >= 0.10 else 0.15 for ov in overlaps]
            lang, conf, is_textless, _, _, _, _, _ = classify_boxes(
                ocr.boxes,
                box_weights=weights,
                use_fasttext=use_fasttext,
            )
            if lang != "unknown" and not is_textless:
                hot_text = "\n".join(b.text.strip() for b in hot_boxes if b.text.strip())
                return MemberLangEval(
                    member=member,
                    lang=lang,
                    confidence=conf,
                    is_textless=False,
                    diff_weighted=True,
                    compare_text=hot_text or ocr.full_text,
                )

    return MemberLangEval(
        member=member,
        lang=ocr.detected_lang,
        confidence=ocr.lang_confidence,
        is_textless=ocr.is_textless or ocr.detected_lang == "none",
        diff_weighted=False,
        compare_text=ocr.full_text,
    )


def evaluate_group_language_policy(
    group: DuplicateGroup,
    *,
    prefer_langs: Sequence[str],
    min_confidence: float = 0.75,
    drop_textless: bool = False,
    use_diff_weighting: bool = True,
    use_fasttext: bool = True,
    allow_rotation: bool = False,
) -> GroupPolicyResult:
    """Evaluate language preference rules for a single duplicate group."""
    diff_masks = (
        _compute_group_diff_masks(group, allow_rotation=allow_rotation)
        if use_diff_weighting
        else {}
    )

    evals: dict[int, MemberLangEval] = {}
    un_ocrd = 0
    for m in group.members:
        if m.image.id is None:
            continue
        ev = _evaluate_member_lang(
            m,
            diff_masks.get(m.image.id),
            use_fasttext=use_fasttext,
        )
        if ev is None:
            un_ocrd += 1
        else:
            evals[m.image.id] = ev

    if not evals:
        return GroupPolicyResult(
            group_id=group.group_id,
            target_lang=None,
            skipped_reason="no OCR results available",
            ambiguous_members=len(group.members),
        )

    # Pick highest-priority language present above confidence threshold
    target_lang: str | None = None
    for lang_code in prefer_langs:
        if any(
            (not ev.is_textless) and ev.lang == lang_code and ev.confidence >= min_confidence
            for ev in evals.values()
        ):
            target_lang = lang_code
            break

    if target_lang is None:
        return GroupPolicyResult(
            group_id=group.group_id,
            target_lang=None,
            skipped_reason=f"no confident match for preferred language(s) ({','.join(prefer_langs)})",
            ambiguous_members=len(group.members),
        )

    preferred: list[MemberLangEval] = []
    non_preferred: list[MemberLangEval] = []
    textless: list[MemberLangEval] = []
    ambiguous_count = un_ocrd

    for m in group.members:
        if m.image.id is None or m.image.id not in evals:
            continue
        ev = evals[m.image.id]
        if ev.is_textless:
            if ev.confidence >= min_confidence:
                textless.append(ev)
            else:
                ambiguous_count += 1
        elif ev.lang == target_lang and ev.confidence >= min_confidence:
            preferred.append(ev)
        elif (
            ev.lang not in ("unknown", "mixed", "none")
            and ev.lang != target_lang
            and ev.confidence >= min_confidence
        ):
            non_preferred.append(ev)
        else:
            ambiguous_count += 1

    # Cluster preferred members into same-translation buckets (Smart Split)
    pair_map: dict[tuple[int, int], MatchType] = {}
    for p in group.pairs:
        a, b = (p.id_a, p.id_b) if p.id_a < p.id_b else (p.id_b, p.id_a)
        pair_map[(a, b)] = p.match_type

    parent: dict[int, int] = {ev.member.image.id: ev.member.image.id for ev in preferred if ev.member.image.id is not None}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    for i in range(len(preferred)):
        for j in range(i + 1, len(preferred)):
            ea = preferred[i]
            eb = preferred[j]
            ia = ea.member.image.id
            ib = eb.member.image.id
            if ia is None or ib is None:
                continue
            same_hash = (
                ea.member.image.content_hash is not None
                and ea.member.image.content_hash != ""
                and ea.member.image.content_hash == eb.member.image.content_hash
            )
            key = (ia, ib) if ia < ib else (ib, ia)
            mt = pair_map.get(key)
            same_visual_text = mt in (MatchType.EXACT, MatchType.REENCODED)
            same_ocr = _texts_same_translation(ea.compare_text, eb.compare_text)
            if same_hash or same_visual_text or same_ocr:
                _union(ia, ib)

    buckets_by_root: dict[int, list[MemberLangEval]] = {}
    for ev in preferred:
        assert ev.member.image.id is not None
        buckets_by_root.setdefault(_find(ev.member.image.id), []).append(ev)

    buckets = list(buckets_by_root.values())
    n_translations = len(buckets)
    decisions: list[FlagDecision] = []

    if n_translations == 1:
        # Single preferred-language translation: keep best quality copy, drop redundant re-encodes
        bucket = buckets[0]
        explicit_keeps = [e for e in bucket if e.member.status == ReviewStatus.KEEP]
        eligible = [
            e
            for e in bucket
            if e.member.status not in (ReviewStatus.KEEP, ReviewStatus.DISMISSED)
        ]
        if explicit_keeps:
            for e in eligible:
                assert e.member.image.id is not None
                decisions.append(
                    FlagDecision(
                        group_id=group.group_id,
                        image_id=e.member.image.id,
                        path=e.member.image.path,
                        status=ReviewStatus.DELETE,
                        note=f"auto:lang={target_lang} (redundant copy of kept {target_lang})",
                        detected_lang=e.lang,
                        confidence=e.confidence,
                    )
                )
        elif eligible:
            ordered = sorted(eligible, key=lambda e: _quality_keep_key(e.member))
            keeper = ordered[0]
            assert keeper.member.image.id is not None
            dw = ", diff-weighted" if keeper.diff_weighted else ""
            # Only set KEEP when there is actually something being deleted or multiple copies exist
            if non_preferred or (drop_textless and textless) or len(ordered) >= 2:
                decisions.append(
                    FlagDecision(
                        group_id=group.group_id,
                        image_id=keeper.member.image.id,
                        path=keeper.member.image.path,
                        status=ReviewStatus.KEEP,
                        note=f"auto:lang={target_lang} (preferred, conf={keeper.confidence:.2f}{dw})",
                        detected_lang=keeper.lang,
                        confidence=keeper.confidence,
                    )
                )
                for e in ordered[1:]:
                    assert e.member.image.id is not None
                    decisions.append(
                        FlagDecision(
                            group_id=group.group_id,
                            image_id=e.member.image.id,
                            path=e.member.image.path,
                            status=ReviewStatus.DELETE,
                            note=f"auto:lang={target_lang} (redundant lower-quality copy)",
                            detected_lang=e.lang,
                            confidence=e.confidence,
                        )
                    )
    else:
        # Multiple genuinely distinct translations in the preferred language!
        # Leave each translation's best representative UNREVIEWED for manual choice,
        # while still deduplicating exact/re-encode copies within each bucket.
        for bucket in buckets:
            if len(bucket) < 2:
                continue
            explicit_keeps = [e for e in bucket if e.member.status == ReviewStatus.KEEP]
            eligible = [
                e
                for e in bucket
                if e.member.status not in (ReviewStatus.KEEP, ReviewStatus.DISMISSED)
            ]
            if explicit_keeps:
                for e in eligible:
                    assert e.member.image.id is not None
                    decisions.append(
                        FlagDecision(
                            group_id=group.group_id,
                            image_id=e.member.image.id,
                            path=e.member.image.path,
                            status=ReviewStatus.DELETE,
                            note=f"auto:lang={target_lang} (redundant copy within translation)",
                            detected_lang=e.lang,
                            confidence=e.confidence,
                        )
                    )
            elif len(eligible) >= 2:
                ordered = sorted(eligible, key=lambda e: _quality_keep_key(e.member))
                # Leave ordered[0] UNREVIEWED so user can compare distinct translations
                for e in ordered[1:]:
                    assert e.member.image.id is not None
                    decisions.append(
                        FlagDecision(
                            group_id=group.group_id,
                            image_id=e.member.image.id,
                            path=e.member.image.path,
                            status=ReviewStatus.DELETE,
                            note=f"auto:lang={target_lang} (redundant copy within translation)",
                            detected_lang=e.lang,
                            confidence=e.confidence,
                        )
                    )

    # Flag confident non-preferred language copies for DELETE (respecting KEEP/DISMISSED)
    for e in non_preferred:
        if e.member.status in (ReviewStatus.KEEP, ReviewStatus.DISMISSED):
            continue
        assert e.member.image.id is not None
        dw = ", diff-weighted" if e.diff_weighted else ""
        decisions.append(
            FlagDecision(
                group_id=group.group_id,
                image_id=e.member.image.id,
                path=e.member.image.path,
                status=ReviewStatus.DELETE,
                note=f"auto:lang={e.lang} (preferred={target_lang}, conf={e.confidence:.2f}{dw})",
                detected_lang=e.lang,
                confidence=e.confidence,
            )
        )

    # Handle textless copies
    textless_left = 0
    if drop_textless:
        for e in textless:
            if e.member.status in (ReviewStatus.KEEP, ReviewStatus.DISMISSED):
                continue
            assert e.member.image.id is not None
            decisions.append(
                FlagDecision(
                    group_id=group.group_id,
                    image_id=e.member.image.id,
                    path=e.member.image.path,
                    status=ReviewStatus.DELETE,
                    note=f"auto:textless (preferred={target_lang})",
                    detected_lang="none",
                    confidence=e.confidence,
                )
            )
    else:
        textless_left = len(textless)

    # Final invariant: never flag every member of a group for DELETE
    proposed_delete_ids = {
        d.image_id for d in decisions if d.status == ReviewStatus.DELETE
    }
    all_member_ids = {m.image.id for m in group.members if m.image.id is not None}
    already_delete_ids = {
        m.image.id
        for m in group.members
        if m.image.id is not None and m.status == ReviewStatus.DELETE
    }
    if all_member_ids and all_member_ids.issubset(proposed_delete_ids | already_delete_ids):
        return GroupPolicyResult(
            group_id=group.group_id,
            target_lang=target_lang,
            decisions=[],
            skipped_reason="safety guard prevented flagging all copies in group",
            ambiguous_members=ambiguous_count,
            distinct_preferred_translations=n_translations,
            textless_left_unreviewed=textless_left,
        )

    skipped_reason = ""
    if not decisions:
        if n_translations >= 2:
            skipped_reason = f"{n_translations} distinct {target_lang} translations left unreviewed"
        elif textless_left > 0:
            skipped_reason = f"textless copy left unreviewed (pass --drop-textless to delete)"
        else:
            skipped_reason = "no eligible copies to auto-flag"

    return GroupPolicyResult(
        group_id=group.group_id,
        target_lang=target_lang,
        decisions=decisions,
        skipped_reason=skipped_reason,
        ambiguous_members=ambiguous_count,
        distinct_preferred_translations=n_translations,
        textless_left_unreviewed=textless_left,
    )


def evaluate_language_policy(
    groups: Sequence[DuplicateGroup],
    *,
    prefer_langs: Sequence[str],
    min_confidence: float = 0.75,
    drop_textless: bool = False,
    use_diff_weighting: bool = True,
    use_fasttext: bool = True,
    allow_rotation: bool = False,
) -> PolicyEvaluation:
    """Evaluate language-preference rules across all duplicate groups."""
    langs = parse_prefer_langs(prefer_langs)
    ev = PolicyEvaluation(
        prefer_langs=langs,
        min_confidence=min_confidence,
        drop_textless=drop_textless,
    )
    for grp in groups:
        ev.group_results.append(
            evaluate_group_language_policy(
                grp,
                prefer_langs=langs,
                min_confidence=min_confidence,
                drop_textless=drop_textless,
                use_diff_weighting=use_diff_weighting,
                use_fasttext=use_fasttext,
                allow_rotation=allow_rotation,
            )
        )
    return ev
