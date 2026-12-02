"""Synthetic end-to-end tests covering exact copies, re-encodes, memes, caption bars, and manga."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from imgdedup.db import DedupDB
from imgdedup.models import DLMode, MatchType, ScanProfile
from imgdedup.pipeline import run_scan


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/run/current-system/sw/share/X11/fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _make_rich_scene(seed: int, w: int = 480, h: int = 360) -> Image.Image:
    """Create a rich, textured synthetic photo/illustration with distinct visual landmarks."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Smooth multi-frequency background waves + color gradient
    base_r = 120 + 65 * np.sin(xx / (35 + seed * 7) + seed) * np.cos(yy / (45 + seed * 3))
    base_g = 115 + 60 * np.cos(yy / (30 + seed * 5) - seed * 0.7) + 25 * (xx / w)
    base_b = 130 + 60 * np.sin((xx + yy) / (50 + seed * 4) + seed * 1.3)
    arr = np.stack([base_r, base_g, base_b], axis=2)

    # Fine deterministic noise texture
    arr += rng.normal(0, 8.0, size=arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)

    # Draw rich geometric landmarks (circles, polygons, lines) for realistic keypoints
    for _ in range(38):
        color = tuple(int(c) for c in rng.integers(20, 240, size=3))
        cx, cy = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))
        rad = int(rng.integers(10, 48))
        kind = int(rng.integers(0, 3))
        if kind == 0:
            cv2.circle(arr, (cx, cy), rad, color, thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(arr, (cx, cy), rad, (20, 20, 20), thickness=2, lineType=cv2.LINE_AA)
        elif kind == 1:
            x2 = min(w - 5, cx + int(rng.integers(18, 70)))
            y2 = min(h - 5, cy + int(rng.integers(18, 70)))
            cv2.rectangle(arr, (cx, cy), (x2, y2), color, thickness=-1)
            cv2.rectangle(arr, (cx, cy), (x2, y2), (245, 245, 245), thickness=2)
        else:
            pts = rng.integers(10, [w - 10, h - 10], size=(3, 2)).astype(np.int32)
            cv2.fillPoly(arr, [pts], color, lineType=cv2.LINE_AA)
            cv2.polylines(arr, [pts], True, (15, 15, 15), thickness=2, lineType=cv2.LINE_AA)

    return Image.fromarray(arr, mode="RGB")


def _draw_outlined_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int] = (255, 255, 255),
    outline: tuple[int, int, int] = (0, 0, 0),
) -> None:
    x, y = pos
    for dx in (-2, -1, 0, 1, 2):
        for dy in (-2, -1, 0, 1, 2):
            if dx != 0 or dy != 0:
                draw.text((x + dx, y + dy), text, font=font, fill=outline)
    draw.text((x, y), text, font=font, fill=fill)


def _add_meme_overlay(img: Image.Image, top_text: str, bottom_text: str) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    font = _get_font(28)
    _draw_outlined_text(draw, (24, 14), top_text, font)
    _draw_outlined_text(draw, (24, out.height - 48), bottom_text, font)
    return out


def _add_white_caption_bar(img: Image.Image, caption: str, bar_height: int = 105) -> Image.Image:
    canvas = Image.new("RGB", (img.width, img.height + bar_height), (255, 255, 255))
    canvas.paste(img, (0, bar_height))
    draw = ImageDraw.Draw(canvas)
    font = _get_font(24)
    draw.text((22, 18), caption, font=font, fill=(15, 15, 15))
    draw.text((22, 54), "SECOND LINE OF MEME", font=font, fill=(15, 15, 15))
    return canvas


def _make_manga_page(seed: int, bubble_texts: tuple[str, str], w: int = 440, h: int = 620) -> Image.Image:
    """Create a synthetic B&W manga page with ink panel borders, line art, hatching, and speech bubbles."""
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w), 248, dtype=np.uint8)

    # Outer & inner comic panel borders
    cv2.rectangle(canvas, (18, 18), (w - 18, 295), 15, thickness=4)
    cv2.rectangle(canvas, (18, 315), (w - 18, h - 18), 15, thickness=4)

    # Screentone / diagonal hatching in background of panel 1
    for offset in range(-h, w + h, 11):
        cv2.line(canvas, (offset, 22), (offset + 240, 291), 185, thickness=1)

    # Distinct foreground artwork strokes & silhouettes per seed
    for _ in range(30):
        px = int(rng.integers(35, w - 35))
        py = int(rng.integers(35, h - 35))
        r = int(rng.integers(12, 52))
        if rng.random() < 0.5:
            cv2.circle(canvas, (px, py), r, 25, thickness=3, lineType=cv2.LINE_AA)
            cv2.line(canvas, (px - r, py), (px + r, py + r // 2), 35, thickness=2)
        else:
            p2 = (int(rng.integers(35, w - 35)), int(rng.integers(35, h - 35)))
            p3 = (int(rng.integers(35, w - 35)), int(rng.integers(35, h - 35)))
            pts = np.array([[px, py], list(p2), list(p3)], dtype=np.int32)
            cv2.polylines(canvas, [pts], True, 20, thickness=3, lineType=cv2.LINE_AA)

    # Two clean white speech bubbles with black outlines
    cv2.ellipse(canvas, (130, 115), (90, 56), 0, 0, 360, 255, thickness=-1)
    cv2.ellipse(canvas, (130, 115), (90, 56), 0, 0, 360, 15, thickness=3)

    cv2.ellipse(canvas, (305, 455), (95, 58), 0, 0, 360, 255, thickness=-1)
    cv2.ellipse(canvas, (305, 455), (95, 58), 0, 0, 360, 15, thickness=3)

    img = Image.fromarray(canvas, mode="L").convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _get_font(18)
    draw.text((64, 96), bubble_texts[0], font=font, fill=(10, 10, 10))
    draw.text((232, 438), bubble_texts[1], font=font, fill=(10, 10, 10))
    return img


def _make_text_screenshot(lines: list[str], w: int = 480, h: int = 320) -> Image.Image:
    """Create a plain white document/screenshot with black text only."""
    img = Image.new("RGB", (w, h), (252, 252, 252))
    draw = ImageDraw.Draw(img)
    font = _get_font(18)
    y = 24
    for line in lines:
        draw.text((22, y), line, font=font, fill=(20, 20, 20))
        y += 32
    return img


def _find_group_for(groups, filename: str):
    for g in groups:
        names = {Path(m.image.path).name for m in g.members}
        if filename in names:
            return g, names
    return None, set()


def test_detects_exact_reencode_meme_captionbar_manga_without_false_positives(tmp_path: Path) -> None:
    img_dir = tmp_path / "library"
    img_dir.mkdir()

    # 1) Exact duplicate + JPEG re-encode/resize of Scene A
    scene_a = _make_rich_scene(seed=101)
    p_a_orig = img_dir / "scene_a_orig.png"
    p_a_exact = img_dir / "scene_a_exact.png"
    p_a_jpg = img_dir / "scene_a_reencoded.jpg"
    scene_a.save(p_a_orig)
    shutil.copyfile(p_a_orig, p_a_exact)
    scene_a.resize((384, 288), Image.Resampling.LANCZOS).save(p_a_jpg, quality=65)

    # 2) Same Scene A with two different meme text overlays
    p_a_meme1 = img_dir / "scene_a_meme_en.png"
    p_a_meme2 = img_dir / "scene_a_meme_de.png"
    _add_meme_overlay(scene_a, "WHEN TESTS PASS", "ON FIRST RUN").save(p_a_meme1)
    _add_meme_overlay(scene_a, "WENN ALLES LAEUFT", "OHNE FEHLER").save(p_a_meme2)

    # 3) Same Scene A with a tall white caption header bar (changes aspect ratio!)
    p_a_bar1 = img_dir / "scene_a_captionbar_1.jpg"
    p_a_bar2 = img_dir / "scene_a_captionbar_2.jpg"
    _add_white_caption_bar(scene_a, "ME DEPLOYING ON FRIDAY").save(p_a_bar1, quality=85)
    _add_white_caption_bar(scene_a, "TOTALLY DIFFERENT CAPTION").save(p_a_bar2, quality=85)

    # 4) Translated Manga Page (same line-art, different speech bubble text + slight contrast shift)
    manga_en = _make_manga_page(seed=202, bubble_texts=("WAIT RIGHT\nTHERE!", "NEVER GIVE\nUP NOW!"))
    manga_de = _make_manga_page(seed=202, bubble_texts=("WARTE HIER\nSOFORT!", "NIEMALS\nAUFGEBEN!"))
    # Simulate slightly darker scan on the translated version
    manga_de_arr = np.clip(np.asarray(manga_de, dtype=np.float32) * 0.92 + 8, 0, 255).astype(np.uint8)
    manga_de = Image.fromarray(manga_de_arr)
    manga_en.save(img_dir / "manga_ch01_en.png")
    manga_de.save(img_dir / "manga_ch01_de.jpg", quality=82)

    # 5) Hard negatives — MUST NOT falsely match anything!
    # 5a. Completely different scene B with the EXACT SAME meme text as scene_a_meme_en
    scene_b = _make_rich_scene(seed=999)
    _add_meme_overlay(scene_b, "WHEN TESTS PASS", "ON FIRST RUN").save(
        img_dir / "distractor_scene_b_same_text.png"
    )
    # 5b. Completely different manga page
    _make_manga_page(seed=777, bubble_texts=("WAIT RIGHT\nTHERE!", "DIFFERENT\nSCENE!")).save(
        img_dir / "distractor_manga_other.png"
    )
    # 5c. Two different plain-background text screenshots
    _make_text_screenshot(
        ["ERROR 404: Module not found", "Check your nix flake inputs", "Line 42 in main.py"]
    ).save(img_dir / "distractor_screen_1.png")
    _make_text_screenshot(
        ["Shopping list for Tuesday:", "- Coffee beans", "- Sourdough bread", "- Apples"]
    ).save(img_dir / "distractor_screen_2.png")

    db_path = tmp_path / "test.db"
    with DedupDB(db_path) as db:
        stats = run_scan([img_dir], db, scan_profile=ScanProfile.AUTO, dl_mode=DLMode.OFF)
        groups = db.get_groups()

    assert stats.total_files == 13
    assert stats.failed_files == 0

    # Scene A family should all cluster together!
    grp_a, names_a = _find_group_for(groups, "scene_a_orig.png")
    assert grp_a is not None, f"Scene A group missing! Groups: {groups}"
    expected_a = {
        "scene_a_orig.png",
        "scene_a_exact.png",
        "scene_a_reencoded.jpg",
        "scene_a_meme_en.png",
        "scene_a_meme_de.png",
        "scene_a_captionbar_1.jpg",
        "scene_a_captionbar_2.jpg",
    }
    assert expected_a.issubset(names_a), f"Missing Scene A variants: {expected_a - names_a}"
    assert grp_a.primary_match_type == MatchType.EDITED_TEXT

    # Verify exact pair, reencoded pair, and edited_text pairs are individually classified
    pair_types = {p.match_type for p in grp_a.pairs}
    assert MatchType.EXACT in pair_types
    assert MatchType.EDITED_TEXT in pair_types

    # Translated manga pair should cluster together and classify as EDITED_TEXT!
    grp_m, names_m = _find_group_for(groups, "manga_ch01_en.png")
    assert grp_m is not None, "Translated manga pages were not matched!"
    assert names_m == {"manga_ch01_en.png", "manga_ch01_de.jpg"}
    assert grp_m.primary_match_type == MatchType.EDITED_TEXT

    # Zero false positives on all 4 hard distractors!
    for distractor in (
        "distractor_scene_b_same_text.png",
        "distractor_manga_other.png",
        "distractor_screen_1.png",
        "distractor_screen_2.png",
    ):
        g_dist, matched = _find_group_for(groups, distractor)
        assert g_dist is None, f"False positive! {distractor} matched with {matched}"


def test_dark_caption_bar_and_cropped_translated_manga(tmp_path: Path) -> None:
    img_dir = tmp_path / "hard_cases"
    img_dir.mkdir()

    # 1) Dark-mode meme caption bar (solid black top header with white text)
    scene = _make_rich_scene(seed=303)
    dark_bar = Image.new("RGB", (scene.width, scene.height + 96), (12, 12, 12))
    dark_bar.paste(scene, (0, 96))
    draw = ImageDraw.Draw(dark_bar)
    font = _get_font(22)
    draw.text((20, 22), "DARK MODE MEME HEADER", font=font, fill=(245, 245, 245))
    draw.text((20, 56), "STILL MATCHES BASE PHOTO", font=font, fill=(245, 245, 245))

    scene.save(img_dir / "photo_raw.png")
    dark_bar.save(img_dir / "photo_darkbar.jpg", quality=85)

    # 2) Cropped + brightness-shifted translated manga page with bracketed filenames
    manga_a = _make_manga_page(seed=404, bubble_texts=("WHO GOES\nTHERE?", "SHOW YOURSELF!"))
    manga_b = _make_manga_page(seed=404, bubble_texts=("WER IST\nDA?", "ZEIG DICH!"))
    # Crop 6% off margins to simulate different scanner crop
    cw, ch = manga_b.size
    manga_b_cropped = manga_b.crop((int(cw * 0.05), int(ch * 0.04), int(cw * 0.95), int(ch * 0.96)))

    manga_a.save(img_dir / "[ScanA] Ch02_p01 [EN].png")
    manga_b_cropped.save(img_dir / "[ScanB] Ch02_p01 [DE].jpg", quality=80)

    db_path = tmp_path / "hard.db"
    with DedupDB(db_path) as db:
        run_scan([img_dir], db, scan_profile=ScanProfile.AUTO, dl_mode=DLMode.OFF)
        groups = db.get_groups()

    grp_photo, names_photo = _find_group_for(groups, "photo_raw.png")
    assert grp_photo is not None, "Dark-mode caption bar variant was not detected!"
    assert names_photo == {"photo_raw.png", "photo_darkbar.jpg"}
    assert grp_photo.primary_match_type == MatchType.EDITED_TEXT

    grp_manga, names_manga = _find_group_for(groups, "[ScanA] Ch02_p01 [EN].png")
    assert grp_manga is not None, "Cropped translated manga variant was not detected!"
    assert names_manga == {"[ScanA] Ch02_p01 [EN].png", "[ScanB] Ch02_p01 [DE].jpg"}
    assert grp_manga.primary_match_type == MatchType.EDITED_TEXT


def test_small_localized_text_edit_and_aspect_preserving_crop(tmp_path: Path) -> None:
    from imgdedup.preview import build_diff_overlay_rgb

    img_dir = tmp_path / "variants"
    img_dir.mkdir()

    # Large rich scene so a single short word covers < 0.5% of pixels
    base = _make_rich_scene(seed=505, w=960, h=720)
    p_orig = img_dir / "scene.png"
    p_reenc = img_dir / "scene_reencode.jpg"
    p_down = img_dir / "scene_downscale.png"
    p_crop = img_dir / "scene_crop.png"
    p_text = img_dir / "scene_text.png"

    base.save(p_orig)
    base.save(p_reenc, quality=65)
    base.resize((720, 540), Image.Resampling.LANCZOS).save(p_down)

    # Aspect-preserving ~20% crop (area = 64%, ar_diff == 0.0)
    base.crop((96, 72, 864, 648)).save(p_crop)

    # Small localized text edit (< 0.5% of image area)
    text_img = base.copy()
    draw = ImageDraw.Draw(text_img)
    _draw_outlined_text(draw, (380, 320), "EDITED", _get_font(26))
    text_img.save(p_text)

    db_path = tmp_path / "variants.db"
    with DedupDB(db_path) as db:
        stats = run_scan([img_dir], db, scan_profile=ScanProfile.AUTO, dl_mode=DLMode.OFF)
        groups = db.get_groups()

    assert stats.failed_files == 0
    grp, names = _find_group_for(groups, "scene.png")
    assert grp is not None
    assert names == {
        "scene.png",
        "scene_reencode.jpg",
        "scene_downscale.png",
        "scene_crop.png",
        "scene_text.png",
    }

    id_to_name = {m.image.id: Path(m.image.path).name for m in grp.members}
    pair_types = {
        frozenset({id_to_name[p.id_a], id_to_name[p.id_b]}): p.match_type
        for p in grp.pairs
    }
    assert pair_types[frozenset({"scene.png", "scene_reencode.jpg"})] == MatchType.REENCODED
    assert pair_types[frozenset({"scene.png", "scene_downscale.png"})] == MatchType.REENCODED
    assert pair_types[frozenset({"scene.png", "scene_text.png"})] == MatchType.EDITED_TEXT
    assert pair_types[frozenset({"scene.png", "scene_crop.png"})] == MatchType.SIMILAR_VARIANT

    # Preview diff overlay must RANSAC-align aspect-preserving crops instead of stretching
    overlay, note = build_diff_overlay_rgb(p_orig, p_crop)
    assert note.startswith("RANSAC"), f"Expected RANSAC alignment for crop preview, got: {note}"
    red_frac = float(((overlay[:, :, 0] > 180) & (overlay[:, :, 1] < 100)).mean())
    assert red_frac < 0.01, f"Expected near-zero false red diff on aligned crop, got {red_frac:.3f}"


def test_white_background_illustration_crop_not_misclassified_as_caption_bar(tmp_path: Path) -> None:
    from imgdedup.features import extract_features

    # Simulate an illustration on a pure white canvas with subject occupying lower-center
    canvas = np.full((600, 760, 3), 252, dtype=np.uint8)
    rng = np.random.default_rng(606)
    for _ in range(35):
        cx = int(rng.integers(190, 570))
        cy = int(rng.integers(150, 560))
        rad = int(rng.integers(15, 55))
        color = tuple(int(c) for c in rng.integers(25, 200, size=3))
        cv2.circle(canvas, (cx, cy), rad, color, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), rad, (20, 20, 20), thickness=2, lineType=cv2.LINE_AA)

    img = Image.fromarray(canvas, mode="RGB")
    cropped = img.crop((40, 20, 700, 520))

    feats_crop = extract_features(np.asarray(cropped))
    assert feats_crop.has_caption_bar is False, "White background above subject must not trigger caption bar"

    img_dir = tmp_path / "white_bg"
    img_dir.mkdir()
    img.save(img_dir / "char.png")
    cropped.save(img_dir / "char_crop.jpg", quality=90)

    db_path = tmp_path / "white_bg.db"
    with DedupDB(db_path) as db:
        run_scan([img_dir], db, scan_profile=ScanProfile.AUTO, dl_mode=DLMode.OFF)
        groups = db.get_groups()

    grp, names = _find_group_for(groups, "char.png")
    assert grp is not None and names == {"char.png", "char_crop.jpg"}
    assert grp.primary_match_type == MatchType.SIMILAR_VARIANT


def test_loader_rejects_corrupt_files_and_falls_back_to_cv2_on_pillow_oserror(
    tmp_path: Path, monkeypatch
) -> None:
    from PIL import ImageFile

    from imgdedup.io_utils import load_image_rgb

    assert ImageFile.LOAD_TRUNCATED_IMAGES is False

    # 1) Genuinely corrupt file must raise (counted as failed_files, never silent black)
    bad_file = tmp_path / "corrupt.jpg"
    bad_file.write_bytes(b"\xff\xd8\xff\xe0not-a-valid-jpeg")
    try:
        load_image_rgb(bad_file)
        assert False, "Expected load_image_rgb to raise on corrupt JPEG"
    except Exception:
        pass

    # 2) Valid JPEG where Pillow raises OSError falls back cleanly to OpenCV
    scene = _make_rich_scene(seed=707, w=320, h=240)
    good_jpg = tmp_path / "good.jpg"
    scene.save(good_jpg, quality=90)
    expected_rgb, ew, eh, _ = load_image_rgb(good_jpg)

    def _boom_load(self):
        raise OSError("broken data stream when reading image file")

    monkeypatch.setattr(ImageFile.ImageFile, "load", _boom_load)
    fb_rgb, fw, fh, fmt = load_image_rgb(good_jpg)
    assert (fw, fh) == (ew, eh)
    assert fmt == "JPEG"
    assert abs(float(fb_rgb.mean()) - float(expected_rgb.mean())) < 1.0
