"""Tests for SQLite caching, flag-first / delete-later CLI workflow, quarantine/undo, and TUI."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

from typer.testing import CliRunner

from imgdedup.cli import app
from imgdedup.db import DedupDB
from imgdedup.models import DLMode, ReviewStatus
from imgdedup.pipeline import run_scan
from imgdedup.tui import ReviewApp
from tests.test_synthetic_pipeline import _add_meme_overlay, _make_rich_scene

runner = CliRunner()


def _create_small_dataset(img_dir: Path) -> dict[str, Path]:
    img_dir.mkdir(parents=True, exist_ok=True)
    scene = _make_rich_scene(seed=42)
    orig = img_dir / "base.png"
    exact = img_dir / "base_copy.png"
    edited = img_dir / "base_meme.png"
    other = img_dir / "unique.png"

    scene.save(orig)
    shutil.copyfile(orig, exact)
    _add_meme_overlay(scene, "HELLO WORLD", "BOTTOM CAPTION").save(edited)
    _make_rich_scene(seed=888).save(other)

    return {"orig": orig, "exact": exact, "edited": edited, "other": other}


def test_sqlite_cache_and_flag_preservation(tmp_path: Path) -> None:
    files = _create_small_dataset(tmp_path / "imgs")
    db_path = tmp_path / "state.db"

    with DedupDB(db_path) as db:
        s1 = run_scan([tmp_path / "imgs"], db, dl_mode=DLMode.OFF)
        assert s1.indexed_files == 4
        assert s1.cached_files == 0
        assert s1.total_groups == 1

        # Flag one file for deletion
        rec = db.get_image_by_path(str(files["exact"].resolve()))
        assert rec is not None and rec.id is not None
        db.set_flag(rec.id, ReviewStatus.DELETE)

        # Re-scan: all 4 files hit cache AND flag is preserved
        s2 = run_scan([tmp_path / "imgs"], db, dl_mode=DLMode.OFF)
        assert s2.cached_files == 4
        assert s2.indexed_files == 0

        flagged = db.get_flagged_for_deletion()
        assert len(flagged) == 1
        assert Path(flagged[0][1].image.path) == files["exact"].resolve()


def test_cli_flag_first_quarantine_and_undo(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    files = _create_small_dataset(img_dir)
    db_path = tmp_path / "state.db"
    quarantine_dir = tmp_path / "quarantine"

    # 1. Scan
    res = runner.invoke(app, ["scan", str(img_dir), "--db", str(db_path), "--dl", "off"])
    assert res.exit_code == 0, res.output

    # 2. List as JSON
    res = runner.invoke(app, ["list", "--db", str(db_path), "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert len(data) == 1
    assert len(data[0]["members"]) == 3

    # 3. Auto-flag exact copies (only marks exact duplicate, leaves edited meme unflagged)
    res = runner.invoke(app, ["flag", "--auto-exact", "--db", str(db_path)])
    assert res.exit_code == 0, res.output
    # Both exact files MUST still exist on disk (flag first!)
    assert files["orig"].exists()
    assert files["exact"].exists()

    # 4. Apply dry-run (default) -> does NOT touch disk
    res = runner.invoke(app, ["apply", "--db", str(db_path), "--quarantine", str(quarantine_dir)])
    assert res.exit_code == 0, res.output
    assert "DRY RUN" in res.output
    assert files["orig"].exists()
    assert files["exact"].exists()

    # 5. Apply with --execute --yes -> moves exact copy to quarantine + writes undo manifest
    res = runner.invoke(
        app,
        [
            "apply",
            "--execute",
            "--yes",
            "--db",
            str(db_path),
            "--quarantine",
            str(quarantine_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    manifests = list(quarantine_dir.glob("undo_manifest_*.json"))
    assert len(manifests) == 1
    # One of the exact copies was quarantined, the other remains
    remaining_exact = int(files["orig"].exists()) + int(files["exact"].exists())
    assert remaining_exact == 1
    assert files["edited"].exists()

    # 6. Undo restores quarantined file cleanly!
    res = runner.invoke(app, ["undo", str(manifests[0])])
    assert res.exit_code == 0, res.output
    assert files["orig"].exists()
    assert files["exact"].exists()


def test_apply_safety_guard_blocks_deleting_all_in_group(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    files = _create_small_dataset(img_dir)
    db_path = tmp_path / "state.db"

    res = runner.invoke(app, ["scan", str(img_dir), "--db", str(db_path), "--dl", "off"])
    assert res.exit_code == 0, res.output

    # Flag EVERY member of the duplicate group for deletion
    res = runner.invoke(
        app,
        [
            "flag",
            "--db",
            str(db_path),
            "--delete",
            str(files["orig"]),
            "--delete",
            str(files["exact"]),
            "--delete",
            str(files["edited"]),
        ],
    )
    assert res.exit_code == 0, res.output

    # Apply without --allow-delete-all MUST skip the group and delete nothing
    res = runner.invoke(
        app,
        ["apply", "--execute", "--permanent", "--yes", "--db", str(db_path)],
    )
    assert res.exit_code == 0, res.output
    assert "Safety guard" in res.output
    assert files["orig"].exists()
    assert files["exact"].exists()
    assert files["edited"].exists()


def test_tui_smoke_review_and_flagging(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    _create_small_dataset(img_dir)
    db_path = tmp_path / "state.db"

    with DedupDB(db_path) as db:
        run_scan([img_dir], db, dl_mode=DLMode.OFF)

    async def _run_tui() -> None:
        tui = ReviewApp(db_path)
        async with tui.run_test(size=(110, 36)) as pilot:
            await pilot.pause()
            # Cycle preview modes: side-by-side -> diff -> details -> side-by-side
            await pilot.press("v")
            await pilot.pause()
            assert tui.active_preview == "diff"
            await pilot.press("v")
            await pilot.pause()
            assert tui.active_preview == "details"
            await pilot.press("v")
            await pilot.pause()
            assert tui.active_preview == "side-by-side"

            # Switch to members pane, move to 2nd member, flag DELETE
            await pilot.press("tab")
            await pilot.press("down")
            await pilot.press("d")
            await pilot.pause()

            # Cycle filter through flagged and back
            await pilot.press("f")
            await pilot.pause()

    asyncio.run(_run_tui())

    with DedupDB(db_path) as db:
        flagged = db.get_flagged_for_deletion()
        assert len(flagged) == 1


def test_dl_patch_verification_and_embedding_cache(tmp_path: Path) -> None:
    import numpy as np

    from imgdedup.models import ImageRecord, MatchType, VerificationResult
    from imgdedup.verify_dl import DLFeatureBundle, DLEmbedder

    img_dir = tmp_path / "dl_test"
    files = _create_small_dataset(img_dir)
    db_path = tmp_path / "dl.db"

    with DedupDB(db_path) as db:
        run_scan([img_dir], db, dl_mode=DLMode.OFF)
        rec_a = db.get_image_by_path(str(files["orig"].resolve()))
        rec_b = db.get_image_by_path(str(files["edited"].resolve()))
        rec_other = db.get_image_by_path(str(files["other"].resolve()))
        assert rec_a and rec_b and rec_other
        assert rec_a.id and rec_b.id and rec_other.id

        # Test SQLite float32 DL embedding cache round-trip
        vec = np.linspace(0.1, 1.0, 384, dtype=np.float32)
        vec /= np.linalg.norm(vec)
        db.upsert_dl_embedding(rec_a.id, "stub:dinov2", vec)
        db.commit()
        loaded = db.get_dl_embeddings([rec_a.id], "stub:dinov2")
        assert rec_a.id in loaded
        assert np.allclose(loaded[rec_a.id], vec, atol=1e-6)

    # Test DLEmbedder.verify_pair spatial patch-token logic with deterministic stub embeddings
    rng = np.random.default_rng(7)
    base_patches = rng.normal(size=(64, 32)).astype(np.float32)
    base_patches /= np.linalg.norm(base_patches, axis=1, keepdims=True)
    # Simulate 25% of patches altered by heavy text edit, 75% unchanged
    edited_patches = base_patches.copy()
    edited_patches[:16] = rng.normal(size=(16, 32)).astype(np.float32)
    edited_patches[:16] /= np.linalg.norm(edited_patches[:16], axis=1, keepdims=True)

    unrelated_patches = rng.normal(size=(64, 32)).astype(np.float32)
    unrelated_patches /= np.linalg.norm(unrelated_patches, axis=1, keepdims=True)

    def _glob(p: np.ndarray) -> np.ndarray:
        g = p.mean(axis=0)
        return g / np.linalg.norm(g)

    bundles = {
        rec_a.path: DLFeatureBundle(global_emb=_glob(base_patches), patch_embs=base_patches),
        rec_b.path: DLFeatureBundle(global_emb=_glob(edited_patches), patch_embs=edited_patches),
        rec_other.path: DLFeatureBundle(
            global_emb=_glob(unrelated_patches), patch_embs=unrelated_patches
        ),
    }

    class _StubEmbedder(DLEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.backend_id = "stub:dinov2"

        def embed_path(self, path: str | Path, *, with_patches: bool = False) -> DLFeatureBundle:
            return bundles[str(path)]

    embedder = _StubEmbedder()
    cpu_amb = VerificationResult(
        id_a=rec_a.id, id_b=rec_b.id, is_match=False, ambiguous=True, details={}
    )
    res_match = embedder.verify_pair(rec_a, rec_b, cpu_amb)
    assert res_match.is_match is True
    assert res_match.match_type == MatchType.EDITED_TEXT

    cpu_amb_neg = VerificationResult(
        id_a=rec_a.id, id_b=rec_other.id, is_match=False, ambiguous=True, details={}
    )
    res_reject = embedder.verify_pair(rec_a, rec_other, cpu_amb_neg)
    assert res_reject.is_match is False


def test_cli_handles_bracketed_filenames_cleanly(tmp_path: Path) -> None:
    img_dir = tmp_path / "manga"
    img_dir.mkdir()
    scene = _make_rich_scene(seed=55)
    p1 = img_dir / "[ScanGroup] Page 01 [EN].png"
    p2 = img_dir / "[ScanGroup] Page 01 [DE].png"
    scene.save(p1)
    _add_meme_overlay(scene, "CHAPTER ONE", "TRANSLATED").save(p2)

    db_path = tmp_path / "manga.db"
    res = runner.invoke(app, ["scan", str(img_dir), "--db", str(db_path), "--dl", "off"])
    assert res.exit_code == 0, res.output

    res = runner.invoke(app, ["list", "--db", str(db_path)], env={"COLUMNS": "220"})
    assert res.exit_code == 0, res.output
    assert "[ScanGroup] Page 01 [EN].png" in res.output
    assert "[ScanGroup] Page 01 [DE].png" in res.output

    res = runner.invoke(app, ["flag", "--db", str(db_path), "--delete", str(p2)])
    assert res.exit_code == 0, res.output

    res = runner.invoke(app, ["apply", "--db", str(db_path)])
    assert res.exit_code == 0, res.output
    assert "DRY RUN" in res.output


def test_image_protocol_fallback_priority(monkeypatch) -> None:
    import textual_image._terminal as ti_term

    import imgdedup.preview as preview
    from imgdedup.preview import ImageProtocol, detect_image_protocol

    monkeypatch.setattr(preview, "textual_image_available", lambda: True)
    monkeypatch.setattr(preview, "is_interactive_tty", lambda: True)

    # 1) Kitty + Sixel both supported -> Kitty wins
    monkeypatch.setattr(
        ti_term,
        "probe_terminal",
        lambda: ti_term.TerminalCapabilities(ti_term.CellSize(10, 20), sixel=True, tgp=True),
    )
    assert detect_image_protocol(ImageProtocol.AUTO) == ImageProtocol.KITTY

    # 2) Kitty only -> Kitty
    monkeypatch.setattr(
        ti_term,
        "probe_terminal",
        lambda: ti_term.TerminalCapabilities(ti_term.CellSize(10, 20), sixel=False, tgp=True),
    )
    assert detect_image_protocol(ImageProtocol.AUTO) == ImageProtocol.KITTY

    # 3) No Kitty, Sixel supported -> Sixel fallback
    monkeypatch.setattr(
        ti_term,
        "probe_terminal",
        lambda: ti_term.TerminalCapabilities(ti_term.CellSize(10, 20), sixel=True, tgp=False),
    )
    assert detect_image_protocol(ImageProtocol.AUTO) == ImageProtocol.SIXEL

    # 4) Neither supported -> Half-block fallback
    monkeypatch.setattr(
        ti_term,
        "probe_terminal",
        lambda: ti_term.TerminalCapabilities(ti_term.CellSize(10, 20), sixel=False, tgp=False),
    )
    assert detect_image_protocol(ImageProtocol.AUTO) == ImageProtocol.HALFBLOCK

    # 5) Probe exception -> safe Half-block fallback
    def _boom():
        raise TimeoutError("no response")

    monkeypatch.setattr(ti_term, "probe_terminal", _boom)
    assert detect_image_protocol(ImageProtocol.AUTO) == ImageProtocol.HALFBLOCK

    # 6) Non-TTY -> AUTO falls back immediately to Half-block without probing
    monkeypatch.setattr(preview, "is_interactive_tty", lambda: False)
    assert detect_image_protocol(ImageProtocol.AUTO) == ImageProtocol.HALFBLOCK

    # 7) Explicit Kitty/Sixel falls back to Half-block if textual-image is unavailable
    monkeypatch.setattr(preview, "textual_image_available", lambda: False)
    assert detect_image_protocol(ImageProtocol.KITTY) == ImageProtocol.HALFBLOCK
    assert detect_image_protocol(ImageProtocol.SIXEL) == ImageProtocol.HALFBLOCK


def test_tui_kitty_sixel_and_protocol_cycling(tmp_path: Path, monkeypatch) -> None:
    from textual.containers import Horizontal
    from textual.widgets import Static

    from imgdedup.preview import ImageProtocol, ensure_probe_seeded

    ensure_probe_seeded()
    import textual_image.renderable.tgp as tgp_mod
    from textual_image.widget import SixelImage, TGPImage

    tgp_calls: list[dict] = []
    monkeypatch.setattr(
        tgp_mod,
        "_send_tgp_message",
        lambda *, payload=None, **kwargs: tgp_calls.append({"payload": bool(payload), **kwargs}),
    )

    img_dir = tmp_path / "imgs"
    _create_small_dataset(img_dir)
    db_path = tmp_path / "state.db"

    with DedupDB(db_path) as db:
        run_scan([img_dir], db, dl_mode=DLMode.OFF)

    async def _run_tui() -> None:
        tui = ReviewApp(db_path, protocol=ImageProtocol.KITTY)
        async with tui.run_test(size=(110, 36)) as pilot:
            await pilot.pause()
            # Kitty TGPImage widgets mounted & displaying images
            assert tui.protocol == ImageProtocol.KITTY
            assert isinstance(tui._img_left, TGPImage)
            assert isinstance(tui._img_right, TGPImage)
            assert tui._img_left.image is not None
            assert tui._img_right.image is not None
            assert tui.query_one("#preview-graphics", Horizontal).display is True
            assert tui.query_one("#preview-body", Static).display is False

            # Diff mode in Kitty still uses TGPImage widgets
            await pilot.press("v")
            await pilot.pause()
            assert tui.active_preview == "diff"
            assert tui._img_left.image is not None
            assert tui._img_right.image is not None

            # Details mode hides & clears graphics widgets (frees Kitty image buffers)
            await pilot.press("v")
            await pilot.pause()
            assert tui.active_preview == "details"
            assert tui._img_left.image is None
            assert tui._img_right.image is None
            assert tui.query_one("#preview-graphics", Horizontal).display is False
            assert tui.query_one("#preview-body", Static).display is True

            # Back to side-by-side, then cycle renderer Kitty -> Sixel -> Half-block
            await pilot.press("v")
            await pilot.pause()
            await pilot.press("r")
            await pilot.pause()
            assert tui.protocol == ImageProtocol.SIXEL
            assert isinstance(tui._img_left, SixelImage)
            assert isinstance(tui._img_right, SixelImage)
            assert tui._img_left.image is not None
            assert tui.query_one("#preview-graphics", Horizontal).display is True

            await pilot.press("r")
            await pilot.pause()
            assert tui.protocol == ImageProtocol.HALFBLOCK
            assert tui.query_one("#preview-graphics", Horizontal).display is False
            assert tui.query_one("#preview-body", Static).display is True

    asyncio.run(_run_tui())

    # Verify Kitty TGP upload, virtual placement (U=1), and delete cleanup (a='d') were invoked
    assert any(c.get("f") == 100 for c in tgp_calls), "Expected Kitty image upload messages"
    assert any(c.get("a") == "p" and c.get("U") == 1 for c in tgp_calls), "Expected Kitty virtual placement"
    assert any(c.get("a") == "d" for c in tgp_calls), "Expected Kitty image cleanup on clear/unmount"
