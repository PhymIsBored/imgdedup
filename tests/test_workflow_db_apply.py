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


def test_cli_short_help_xdg_default_db_and_sqlite_export(tmp_path: Path, monkeypatch) -> None:
    # 1) -h works on root and subcommands
    for args in (["-h"], ["scan", "-h"], ["review", "-h"], ["export", "-h"], ["list", "-h"]):
        res = runner.invoke(app, args)
        assert res.exit_code == 0, f"{args} failed: {res.output}"
        assert "Usage:" in res.output

    # 2) Default DB silently uses $XDG_CACHE_HOME/imgdedup/imgdedup.db
    xdg_cache = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))
    monkeypatch.delenv("IMGDEDUP_DB", raising=False)

    img_dir = tmp_path / "imgs"
    files = _create_small_dataset(img_dir)

    res = runner.invoke(app, ["scan", str(img_dir), "--dl", "off"])
    assert res.exit_code == 0, res.output
    expected_db = xdg_cache / "imgdedup" / "imgdedup.db"
    assert expected_db.exists(), "Expected default DB in XDG cache dir"

    # List reads default XDG DB and never displays ★
    res = runner.invoke(app, ["list"], env={"COLUMNS": "200"})
    assert res.exit_code == 0, res.output
    assert "★" not in res.output
    assert "base.png" in res.output

    # Flag a file in the default DB, then export as a reloadable SQLite DB
    res = runner.invoke(app, ["flag", "--delete", str(files["exact"])])
    assert res.exit_code == 0, res.output

    exported_db = tmp_path / "exports" / "snapshot.db"
    res = runner.invoke(app, ["export", "-o", str(exported_db)])
    assert res.exit_code == 0, res.output
    assert exported_db.exists()

    # Point CLI commands directly at the exported SQLite DB
    res = runner.invoke(app, ["list", "--db", str(exported_db), "--json"])
    assert res.exit_code == 0, res.output
    exported_groups = json.loads(res.stdout)
    assert len(exported_groups) == 1
    statuses = {Path(m["path"]).name: m["status"] for m in exported_groups[0]["members"]}
    assert statuses["base_copy.png"] == "delete"

    # JSON export still works cleanly alongside SQLite export
    exported_json = tmp_path / "exports" / "report.json"
    res = runner.invoke(app, ["export", "-o", str(exported_json)])
    assert res.exit_code == 0, res.output
    payload = json.loads(exported_json.read_text(encoding="utf-8"))
    assert payload["summary"]["total_groups"] == 1


def test_tui_cursor_preserved_vim_jump_pin_left_keep_current_and_open_keys(
    tmp_path: Path, monkeypatch
) -> None:
    from textual.widgets import DataTable

    import imgdedup.tui as tui_mod

    img_dir = tmp_path / "imgs"
    _create_small_dataset(img_dir)
    db_path = tmp_path / "state.db"

    with DedupDB(db_path) as db:
        run_scan([img_dir], db, dl_mode=DLMode.OFF)

    opened_cmds: list[list[str]] = []

    class _DummyProc:
        pass

    def _fake_popen(cmd, **kwargs):
        opened_cmds.append(list(cmd))
        return _DummyProc()

    monkeypatch.setattr(tui_mod.subprocess, "Popen", _fake_popen)

    async def _run_tui() -> None:
        tui = ReviewApp(db_path)
        async with tui.run_test(size=(120, 38)) as pilot:
            await pilot.pause()
            mtable = tui.query_one("#members-table", DataTable)

            # Focus members table and jump via Vim-style `<number><Enter>`
            await pilot.press("tab")
            await pilot.pause()
            assert mtable.has_focus

            # Jump to #3 via "3" + Enter
            await pilot.press("3", "enter")
            await pilot.pause()
            assert tui.current_member_idx == 2
            assert mtable.cursor_row == 2

            # Edit jump buffer with Backspace ("2" -> Backspace -> "1" -> Enter)
            await pilot.press("2", "backspace", "1", "enter")
            await pilot.pause()
            assert tui.current_member_idx == 0
            assert mtable.cursor_row == 0

            # Escape cancels jump buffer without moving cursor
            await pilot.press("3", "escape", "enter")
            await pilot.pause()
            assert tui.current_member_idx == 0
            assert tui._jump_buffer == ""

            # Move to #3 and edit flags repeatedly -> cursor MUST stay on row 2
            await pilot.press("3", "enter")
            await pilot.pause()
            for key in ("d", "k", "u", "d"):
                await pilot.press(key)
                await pilot.pause()
                assert tui.current_member_idx == 2, f"Cursor reset after pressing {key!r}"
                assert mtable.cursor_row == 2, f"Table cursor reset after pressing {key!r}"

            # Clear flag, test `o` (Open Pair) vs `O` (Open Selected)
            await pilot.press("u")
            await pilot.pause()
            grp = tui._current_group()
            assert grp is not None

            opened_cmds.clear()
            await pilot.press("o")
            await pilot.pause()
            assert len(opened_cmds) == 2
            assert opened_cmds[0] == ["xdg-open", grp.members[0].image.path]
            assert opened_cmds[1] == ["xdg-open", grp.members[2].image.path]

            opened_cmds.clear()
            await pilot.press("O")
            await pilot.pause()
            assert opened_cmds == [["xdg-open", grp.members[2].image.path]]

            # Pin #2 as left comparison image with `s`, then compare against #3
            await pilot.press("2", "enter")
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            assert tui._pinned_left_id == grp.members[1].image.id

            await pilot.press("3", "enter")
            await pilot.pause()
            ref, ref_num, sel, sel_num, is_pinned = tui._reference_and_selected(grp)
            assert is_pinned is True
            assert (ref_num, sel_num) == (2, 3)
            assert ref.image.id == grp.members[1].image.id
            assert sel.image.id == grp.members[2].image.id

            # Unpin #2
            await pilot.press("2", "enter")
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            assert tui._pinned_left_id is None

            # Press `a` on #2 -> keeps #2 (current) and flags #1 and #3 for DELETE, cursor stays on #2
            await pilot.press("a")
            await pilot.pause()
            assert tui.current_member_idx == 1
            assert mtable.cursor_row == 1

    asyncio.run(_run_tui())

    with DedupDB(db_path) as db:
        groups = db.get_groups()
        assert len(groups) == 1
        members = groups[0].members
        assert members[0].status == ReviewStatus.DELETE
        assert members[1].status == ReviewStatus.KEEP
        assert members[2].status == ReviewStatus.DELETE


def test_tui_preview_lru_cache_and_async_worker_avoids_redundant_decodes(
    tmp_path: Path, monkeypatch
) -> None:
    import imgdedup.preview as preview_mod
    from imgdedup.preview import ImageProtocol, clear_preview_caches

    clear_preview_caches()

    img_dir = tmp_path / "imgs"
    _create_small_dataset(img_dir)
    db_path = tmp_path / "state.db"

    with DedupDB(db_path) as db:
        run_scan([img_dir], db, dl_mode=DLMode.OFF)

    real_load = preview_mod.load_image_rgb
    decode_calls: list[str] = []

    def _counting_load(path, *, max_dim=None):
        decode_calls.append(Path(path).name)
        return real_load(path, max_dim=max_dim)

    monkeypatch.setattr(preview_mod, "load_image_rgb", _counting_load)

    async def _run_tui() -> None:
        tui = ReviewApp(db_path, protocol=ImageProtocol.HALFBLOCK, async_preview=True)
        async with tui.run_test(size=(110, 36)) as pilot:
            await pilot.pause()
            await tui.workers.wait_for_complete()
            await pilot.pause()

            # Prefetch + initial render should have decoded each of the 3 group members at most once
            initial_count = len(decode_calls)
            assert initial_count <= 3, f"Expected <=3 disk decodes, got {decode_calls}"

            # Navigate through all members, toggle diff view, and edit flags -> 0 new disk decodes!
            await pilot.press("tab")
            await pilot.press("2", "enter")
            await pilot.pause()
            await pilot.press("3", "enter")
            await pilot.pause()
            await pilot.press("d")
            await pilot.pause()
            await pilot.press("k")
            await pilot.pause()
            await pilot.press("v")  # diff mode reuses cached RGB arrays!
            await pilot.pause()
            await tui.workers.wait_for_complete()
            await pilot.pause()
            await pilot.press("v")  # details
            await pilot.pause()
            await pilot.press("v")  # back to side-by-side
            await pilot.pause()
            await tui.workers.wait_for_complete()

            assert len(decode_calls) == initial_count, (
                f"Expected 0 redundant disk decodes after caching, got extra calls: "
                f"{decode_calls[initial_count:]}"
            )

    asyncio.run(_run_tui())


def test_tui_jump_bar_in_active_pane_not_status_bar(tmp_path: Path) -> None:
    from textual.widgets import DataTable, Static

    img_dir = tmp_path / "imgs"
    _create_small_dataset(img_dir)
    # Add a second duplicate group so both panes have multiple rows
    scene2 = _make_rich_scene(seed=123)
    g2a = img_dir / "second.png"
    g2b = img_dir / "second_copy.png"
    scene2.save(g2a)
    shutil.copyfile(g2a, g2b)

    db_path = tmp_path / "state.db"
    with DedupDB(db_path) as db:
        run_scan([img_dir], db, dl_mode=DLMode.OFF)

    async def _run_tui() -> None:
        tui = ReviewApp(db_path)
        async with tui.run_test(size=(120, 38)) as pilot:
            await pilot.pause()
            g_bar = tui.query_one("#groups-jump-bar", Static)
            m_bar = tui.query_one("#members-jump-bar", Static)
            status_bar = tui.query_one("#status-bar", Static)
            gtable = tui.query_one("#groups-table", DataTable)
            mtable = tui.query_one("#members-table", DataTable)

            assert g_bar.display is False
            assert m_bar.display is False
            assert gtable.has_focus

            # Typing digits in Groups pane shows #groups-jump-bar only (NOT #status-bar)
            await pilot.press("2")
            await pilot.pause()
            assert g_bar.display is True
            assert m_bar.display is False
            assert "2" in str(g_bar.render())
            assert "Jump" not in str(status_bar.render())

            # Escape cancels and hides #groups-jump-bar
            await pilot.press("escape")
            await pilot.pause()
            assert g_bar.display is False

            # Switch to Members pane; typing digits shows #members-jump-bar only
            await pilot.press("tab")
            await pilot.pause()
            assert mtable.has_focus
            await pilot.press("3")
            await pilot.pause()
            assert m_bar.display is True
            assert g_bar.display is False
            assert "3" in str(m_bar.render())
            assert "Jump" not in str(status_bar.render())

            # Enter jumps and hides #members-jump-bar
            await pilot.press("enter")
            await pilot.pause()
            assert m_bar.display is False
            assert tui.current_member_idx == 2
            assert mtable.cursor_row == 2

    asyncio.run(_run_tui())


def test_foot_safe_sixel_sanitization_and_view_mode_cycling(tmp_path: Path) -> None:
    import re

    from textual.containers import Horizontal, Vertical

    from imgdedup.preview import ImageProtocol, ensure_probe_seeded, sanitize_sixel_for_foot

    ensure_probe_seeded()
    from textual_image.widget import SixelImage

    # Unit-check sanitizer on a raw P2=0 sixel with trailing '-'
    raw = '\x1bP0;0;0q"1;1;10;7#0;2;100;100;100#0~~~~-\x1b\\'
    sanitized = sanitize_sixel_for_foot(raw)
    assert sanitized.startswith("\x1bP0;1;0q")
    assert not sanitized.endswith("-\x1b\\")
    assert sanitized.endswith("\x1b\\")

    img_dir = tmp_path / "imgs"
    _create_small_dataset(img_dir)
    db_path = tmp_path / "state.db"
    with DedupDB(db_path) as db:
        run_scan([img_dir], db, dl_mode=DLMode.OFF)

    def _extract_sixel_streams(widget) -> list[str]:
        children = list(widget.children)
        assert children, "Expected _FootSafeSixelImpl child widget"
        impl = children[0]
        assert impl.content_region.width > 0 and impl.content_region.height > 0
        lines = impl.render_lines(impl.content_region.reset_offset)
        joined = "".join(seg.text for strip in lines for seg in strip)
        return re.findall(r"\x1bP.*?\x1b\\", joined, flags=re.S)

    async def _run_tui() -> None:
        tui = ReviewApp(db_path, protocol=ImageProtocol.SIXEL, async_preview=False)
        async with tui.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            graphics = tui.query_one("#preview-graphics", Horizontal)
            slot_left = tui.query_one("#preview-slot-left", Vertical)
            slot_right = tui.query_one("#preview-slot-right", Vertical)

            # Side-by-side in Sixel: single composited FootSafeSixelImage, P2=1, no trailing '-'
            assert tui.protocol == ImageProtocol.SIXEL
            assert isinstance(tui._img_left, SixelImage)
            assert graphics.display is True
            assert slot_right.display is False
            assert slot_left.has_class("sixel-single")
            assert tui._img_left.image is not None
            streams = _extract_sixel_streams(tui._img_left)
            assert len(streams) == 1
            assert streams[0].startswith("\x1bP0;1;0q")
            assert not streams[0].endswith("-\x1b\\")

            # Cycle to diff: still single composited Sixel with sanitized output
            await pilot.press("v")
            await pilot.pause()
            assert tui.active_preview == "diff"
            assert graphics.display is True
            assert slot_right.display is False
            assert tui._img_left.image is not None
            streams = _extract_sixel_streams(tui._img_left)
            assert len(streams) == 1
            assert streams[0].startswith("\x1bP0;1;0q")
            assert not streams[0].endswith("-\x1b\\")

            # Cycle to details: graphics hidden & cleared
            await pilot.press("v")
            await pilot.pause()
            assert tui.active_preview == "details"
            assert graphics.display is False
            assert tui._img_left.image is None

            # Cycle back to side-by-side: immediately renders full composited Sixel again
            await pilot.press("v")
            await pilot.pause()
            assert tui.active_preview == "side-by-side"
            assert graphics.display is True
            assert slot_right.display is False
            assert tui._img_left.image is not None
            streams = _extract_sixel_streams(tui._img_left)
            assert len(streams) == 1
            assert streams[0].startswith("\x1bP0;1;0q")
            assert not streams[0].endswith("-\x1b\\")

    asyncio.run(_run_tui())


def test_cli_global_db_option_and_export_help(tmp_path: Path, monkeypatch) -> None:
    # 1) Root -h lists global --db; export -h stays clean without --db
    root_help = runner.invoke(app, ["-h"], env={"COLUMNS": "140"})
    assert root_help.exit_code == 0, root_help.output
    assert "--db" in root_help.output
    assert "IMGDEDUP_DB" in root_help.output

    export_help = runner.invoke(app, ["export", "-h"], env={"COLUMNS": "140"})
    assert export_help.exit_code == 0, export_help.output
    assert "--output" in export_help.output
    assert "--format" in export_help.output
    # --db should NOT appear as an option flag in export -h (only referenced in description)
    option_lines = [ln for ln in export_help.output.splitlines() if ln.strip().startswith("│ --")]
    assert not any("--db" in ln for ln in option_lines), export_help.output

    # 2) Global --db works across scan, list, export, status AND overrides IMGDEDUP_DB
    img_dir = tmp_path / "imgs"
    _create_small_dataset(img_dir)
    env_db = tmp_path / "env.db"
    custom_db = tmp_path / "custom.db"
    snap_db = tmp_path / "snapshot.db"
    monkeypatch.setenv("IMGDEDUP_DB", str(env_db))

    res = runner.invoke(app, ["--db", str(custom_db), "scan", str(img_dir), "--quality", "fast"])
    assert res.exit_code == 0, res.output
    assert custom_db.exists()
    assert not env_db.exists(), "Explicit global --db must override IMGDEDUP_DB"

    res = runner.invoke(
        app,
        ["--db", str(custom_db), "export", "-o", str(snap_db)],
        env={"COLUMNS": "240"},
    )
    assert res.exit_code == 0, res.output
    assert snap_db.exists()
    assert f"imgdedup --db {snap_db} review" in res.output

    # Both global and subcommand --db work on the exported snapshot
    res_global = runner.invoke(app, ["--db", str(snap_db), "list", "--json"])
    assert res_global.exit_code == 0, res_global.output
    assert len(json.loads(res_global.stdout)) == 1

    res_sub = runner.invoke(app, ["list", "--db", str(snap_db), "--json"])
    assert res_sub.exit_code == 0, res_sub.output
    assert len(json.loads(res_sub.stdout)) == 1


def test_cli_scan_quality_presets_and_overrides(tmp_path: Path, monkeypatch) -> None:
    import imgdedup.cli as cli_mod
    from imgdedup.cli import ScanQuality, _resolve_scan_preset
    from imgdedup.models import ScanStats
    from imgdedup.verify_dl import BEST_DINOV2_MODEL, DEFAULT_DINOV2_MODEL

    # Direct unit tests for preset resolution & overrides
    assert _resolve_scan_preset(
        quality=ScanQuality.FAST,
        best=False,
        dl=None,
        dl_recall=None,
        dl_model=None,
        allow_rotation=None,
        exhaustive=None,
    ) == (ScanQuality.FAST, DLMode.OFF, False, DEFAULT_DINOV2_MODEL, False, False)

    assert _resolve_scan_preset(
        quality=ScanQuality.BALANCED,
        best=False,
        dl=None,
        dl_recall=None,
        dl_model=None,
        allow_rotation=None,
        exhaustive=None,
    ) == (ScanQuality.BALANCED, DLMode.AUTO, False, DEFAULT_DINOV2_MODEL, False, False)

    assert _resolve_scan_preset(
        quality=ScanQuality.BALANCED,
        best=True,
        dl=None,
        dl_recall=None,
        dl_model=None,
        allow_rotation=None,
        exhaustive=None,
    ) == (ScanQuality.BEST, DLMode.ALWAYS, True, BEST_DINOV2_MODEL, True, True)

    # Explicit overrides take precedence over --best
    assert _resolve_scan_preset(
        quality=ScanQuality.BALANCED,
        best=True,
        dl=DLMode.OFF,
        dl_recall=False,
        dl_model="custom_model",
        allow_rotation=False,
        exhaustive=False,
    ) == (ScanQuality.BEST, DLMode.OFF, False, "custom_model", False, False)

    # CLI integration check (monkeypatch run_scan to capture resolved args fast)
    captured: list[dict] = []

    def _fake_run_scan(paths, store, **kwargs):
        captured.append(kwargs)
        return ScanStats(dl_backend_used="disabled (cpu-only)")

    monkeypatch.setattr(cli_mod, "run_scan", _fake_run_scan)
    monkeypatch.setattr(
        cli_mod, "dl_backend_status", lambda onnx_model=None, *, model_name=DEFAULT_DINOV2_MODEL: (False, "no torch")
    )

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    db_path = tmp_path / "presets.db"

    wide = {"COLUMNS": "200"}

    # 1) --quality fast
    res = runner.invoke(app, ["--db", str(db_path), "scan", str(img_dir), "--quality", "fast"], env=wide)
    assert res.exit_code == 0, res.output
    assert captured[-1]["dl_mode"] == DLMode.OFF
    assert captured[-1]["dl_recall"] is False
    assert captured[-1]["allow_rotation"] is False
    assert captured[-1]["exhaustive"] is False
    assert "Quality: fast" in res.output

    # 2) --best warns cleanly when DL deps are missing, yet forwards all best-preset flags
    res = runner.invoke(app, ["--db", str(db_path), "scan", str(img_dir), "--best"], env=wide)
    assert res.exit_code == 0, res.output
    assert "nix develop .#dl" in res.output
    assert captured[-1]["dl_mode"] == DLMode.ALWAYS
    assert captured[-1]["dl_recall"] is True
    assert captured[-1]["dl_model"] == BEST_DINOV2_MODEL
    assert captured[-1]["allow_rotation"] is True
    assert captured[-1]["exhaustive"] is True
    assert "Quality: best" in res.output

    # 3) --best with explicit --dl off --no-exhaustive overrides cleanly & suppresses DL warning
    res = runner.invoke(
        app,
        ["--db", str(db_path), "scan", str(img_dir), "--best", "--dl", "off", "--no-exhaustive"],
        env=wide,
    )
    assert res.exit_code == 0, res.output
    assert "nix develop .#dl" not in res.output
    assert captured[-1]["dl_mode"] == DLMode.OFF
    assert captured[-1]["dl_recall"] is False
    assert captured[-1]["exhaustive"] is False
    assert captured[-1]["allow_rotation"] is True

    # 3b) --quality fast with explicit --dl-recall promotes DL from off -> auto so override takes effect
    res = runner.invoke(
        app,
        ["--db", str(db_path), "scan", str(img_dir), "--quality", "fast", "--dl-recall"],
        env=wide,
    )
    assert res.exit_code == 0, res.output
    assert captured[-1]["dl_mode"] == DLMode.AUTO
    assert captured[-1]["dl_recall"] is True

    # 4) --best-gpu with DL missing warns recommending .#dl-cuda (and honors --no-exhaustive in warning text)
    from imgdedup.verify_dl import BEST_GPU_DINOV2_MODEL

    res = runner.invoke(app, ["--db", str(db_path), "scan", str(img_dir), "--best-gpu"], env=wide)
    assert res.exit_code == 0, res.output
    assert "nix develop .#dl-cuda" in res.output
    assert "Continuing with exhaustive CPU + rotation" in res.output
    assert captured[-1]["dl_model"] == BEST_GPU_DINOV2_MODEL
    assert "Quality: best-gpu" in res.output

    res = runner.invoke(
        app,
        ["--db", str(db_path), "scan", str(img_dir), "--best-gpu", "--no-exhaustive"],
        env=wide,
    )
    assert res.exit_code == 0, res.output
    assert "Continuing with CPU + rotation" in res.output
    assert "exhaustive" not in res.output
    assert captured[-1]["exhaustive"] is False

    # 5) --best-gpu with CPU-only DL falls back cleanly to BEST_DINOV2_MODEL to avoid 4.5GB CPU crawl
    monkeypatch.setattr(
        cli_mod, "dl_backend_status", lambda onnx_model=None, *, model_name=DEFAULT_DINOV2_MODEL: (True, f"timm:{model_name}")
    )
    monkeypatch.setattr(cli_mod, "has_gpu_accelerator", lambda: False)
    res = runner.invoke(app, ["--db", str(db_path), "scan", str(img_dir), "--best-gpu"], env=wide)
    assert res.exit_code == 0, res.output
    assert "nix develop .#dl-cuda" in res.output
    assert captured[-1]["dl_model"] == BEST_DINOV2_MODEL

    # 6) --best-gpu with CUDA GPU active uses BEST_GPU_DINOV2_MODEL and forwards --dl-device
    monkeypatch.setattr(cli_mod, "has_gpu_accelerator", lambda: True)
    monkeypatch.setattr(cli_mod, "check_dl_device_available", lambda _dev: (True, ""))
    res = runner.invoke(
        app,
        ["--db", str(db_path), "scan", str(img_dir), "--quality", "best-gpu", "--dl-device", "cuda"],
        env=wide,
    )
    assert res.exit_code == 0, res.output
    assert "nix develop .#dl-cuda" not in res.output
    assert captured[-1]["dl_mode"] == DLMode.ALWAYS
    assert captured[-1]["dl_recall"] is True
    assert captured[-1]["dl_model"] == BEST_GPU_DINOV2_MODEL
    assert captured[-1]["dl_device"] == "cuda"
    assert captured[-1]["allow_rotation"] is True
    assert captured[-1]["exhaustive"] is True
    assert "Quality: best-gpu" in res.output

    # 7) Explicit negative flags overwrite --best-gpu defaults regardless of flag order
    res = runner.invoke(
        app,
        [
            "--db",
            str(db_path),
            "scan",
            str(img_dir),
            "--no-exhaustive",
            "--best-gpu",
            "--no-dl-recall",
            "--no-allow-rotation",
        ],
        env=wide,
    )
    assert res.exit_code == 0, res.output
    assert captured[-1]["dl_mode"] == DLMode.ALWAYS
    assert captured[-1]["dl_recall"] is False
    assert captured[-1]["dl_model"] == BEST_GPU_DINOV2_MODEL
    assert captured[-1]["allow_rotation"] is False
    assert captured[-1]["exhaustive"] is False

    # 8) Contradictory explicit --dl off --dl-recall warns and keeps dl_recall=False
    res = runner.invoke(
        app,
        ["--db", str(db_path), "scan", str(img_dir), "--best-gpu", "--dl", "off", "--dl-recall"],
        env=wide,
    )
    assert res.exit_code == 0, res.output
    assert "ignoring --dl-recall" in res.output
    assert captured[-1]["dl_mode"] == DLMode.OFF
    assert captured[-1]["dl_recall"] is False


def test_cli_models_command_recommended_full_and_search(monkeypatch) -> None:
    import imgdedup.cli as cli_mod
    from imgdedup.verify_dl import BEST_DINOV2_MODEL, BEST_GPU_DINOV2_MODEL, DEFAULT_DINOV2_MODEL

    # 1) Default `imgdedup models` (CPU-only env) shows recommended subset (including best-gpu), hides extra reg4/giant
    monkeypatch.setattr(cli_mod, "has_torch_timm", lambda: False)
    monkeypatch.setattr(cli_mod, "has_onnxruntime", lambda: False)

    res = runner.invoke(app, ["models"], env={"COLUMNS": "140"})
    assert res.exit_code == 0, res.output
    assert DEFAULT_DINOV2_MODEL in res.output
    assert BEST_DINOV2_MODEL in res.output
    assert BEST_GPU_DINOV2_MODEL in res.output
    assert "vit_large_patch14_dinov2.lvd142m" in res.output
    assert "--onnx-model" in res.output
    assert "vit_base_patch14_reg4_dinov2.lvd142m" not in res.output
    assert "vit_giant_patch14_dinov2.lvd142m" not in res.output
    assert "--full" in res.output

    # 2) `--full` without DL shows all curated variants (including reg4 & non-reg4 giant) + .#dl hint
    res_full_cpu = runner.invoke(app, ["models", "--full"], env={"COLUMNS": "140"})
    assert res_full_cpu.exit_code == 0, res_full_cpu.output
    assert "vit_base_patch14_reg4_dinov2.lvd142m" in res_full_cpu.output
    assert "vit_giant_patch14_dinov2.lvd142m" in res_full_cpu.output
    assert "nix develop .#dl" in res_full_cpu.output

    # 3) `--search` without DL filters curated catalog cleanly
    res_search_cpu = runner.invoke(app, ["models", "--search", "giant"], env={"COLUMNS": "140"})
    assert res_search_cpu.exit_code == 0, res_search_cpu.output
    assert "vit_giant_patch14_dinov2.lvd142m" in res_search_cpu.output
    assert DEFAULT_DINOV2_MODEL not in res_search_cpu.output

    # 4) `--full` & `--search` with CUDA timm available shows GPU name and lists extra pretrained timm models
    fake_timm_models = [
        DEFAULT_DINOV2_MODEL,
        BEST_DINOV2_MODEL,
        BEST_GPU_DINOV2_MODEL,
        "vit_base_patch16_clip_224.openai",
        "vit_small_patch16_dinov3.lvd1689m",
    ]
    monkeypatch.setattr(cli_mod, "has_torch_timm", lambda: True)
    monkeypatch.setattr(cli_mod, "has_onnxruntime", lambda: True)
    monkeypatch.setattr(cli_mod, "dl_device_info", lambda: ("cuda", "NVIDIA GeForce RTX 5070 Ti"))
    monkeypatch.setattr(
        cli_mod,
        "list_timm_pretrained_models",
        lambda pattern="*": [
            m for m in fake_timm_models if pattern == "*" or pattern.strip("*") in m
        ],
    )

    res_full_dl = runner.invoke(app, ["models", "--full"], env={"COLUMNS": "140"})
    assert res_full_dl.exit_code == 0, res_full_dl.output
    assert "NVIDIA GeForce RTX 5070 Ti" in res_full_dl.output
    assert "vit_base_patch16_clip_224.openai" in res_full_dl.output
    assert "vit_small_patch16_dinov3.lvd1689m" in res_full_dl.output

    res_search_dl = runner.invoke(app, ["models", "--search", "clip"], env={"COLUMNS": "140"})
    assert res_search_dl.exit_code == 0, res_search_dl.output
    assert "vit_base_patch16_clip_224.openai" in res_search_dl.output
    assert "vit_small_patch16_dinov3.lvd1689m" not in res_search_dl.output

    # 5) --json emits clean structured JSON for default, --full, and --search
    res_json = runner.invoke(app, ["models", "--json"])
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.stdout)
    assert data["environment"] == {
        "timm_available": True,
        "onnx_available": True,
        "device": "cuda",
        "gpu_name": "NVIDIA GeForce RTX 5070 Ti",
    }
    assert data["full"] is False
    assert data["search"] is None
    assert len(data["curated"]) == 5
    assert data["curated"][0]["name"] == DEFAULT_DINOV2_MODEL
    assert data["curated"][0]["preset"] == "balanced"
    assert data["curated"][0]["is_default"] is True
    assert data["curated"][0]["embed_dim"] == 384
    assert any(m["name"] == BEST_GPU_DINOV2_MODEL and m["preset"] == "best-gpu" for m in data["curated"])
    assert data["timm_models"] == []

    res_full_json = runner.invoke(app, ["models", "--full", "--json"])
    assert res_full_json.exit_code == 0, res_full_json.output
    full_data = json.loads(res_full_json.stdout)
    assert full_data["full"] is True
    assert len(full_data["curated"]) == 9
    assert full_data["timm_models"] == [
        "vit_base_patch16_clip_224.openai",
        "vit_small_patch16_dinov3.lvd1689m",
    ]

    res_search_json = runner.invoke(app, ["models", "--search", "clip", "--json"])
    assert res_search_json.exit_code == 0, res_search_json.output
    search_data = json.loads(res_search_json.stdout)
    assert search_data["search"] == "*clip*"
    assert search_data["timm_models"] == ["vit_base_patch16_clip_224.openai"]

    # 6) Auto-pager triggers on TTY for `--full` with timm models, skipped for default/--no-pager/--json/non-TTY
    paged_contents: list[str] = []

    class _SpyPager:
        def show(self, content: str) -> None:
            paged_contents.append(content)

    monkeypatch.setattr(cli_mod, "_make_pager", lambda: (_SpyPager(), True))

    # Non-TTY: never pages even for `--full`
    monkeypatch.setattr(cli_mod, "_stdout_is_tty", lambda: False)
    res_nontty = runner.invoke(app, ["models", "--full"], env={"COLUMNS": "140"})
    assert res_nontty.exit_code == 0, res_nontty.output
    assert len(paged_contents) == 0

    # TTY: `--full` with timm models pages automatically
    monkeypatch.setattr(cli_mod, "_stdout_is_tty", lambda: True)
    res_tty_full = runner.invoke(app, ["models", "--full"], env={"COLUMNS": "140"})
    assert res_tty_full.exit_code == 0, res_tty_full.output
    assert len(paged_contents) == 1
    assert "vit_base_patch16_clip_224.openai" in paged_contents[0]

    # TTY: default `models`, `--full --no-pager`, and `--full --json` do NOT invoke pager
    paged_contents.clear()
    for args in (["models"], ["models", "--full", "--no-pager"], ["models", "--full", "--json"]):
        r = runner.invoke(app, args, env={"COLUMNS": "140"})
        assert r.exit_code == 0, r.output
    assert paged_contents == []


def test_dl_embed_paths_batch_batches_and_caches(tmp_path: Path) -> None:
    import numpy as np

    from imgdedup.verify_dl import DLEmbedder, DLFeatureBundle

    files = _create_small_dataset(tmp_path / "imgs")
    batch_sizes: list[int] = []

    class _BatchStubEmbedder(DLEmbedder):
        def _ensure_loaded(self) -> None:
            self._initialized = True
            self.backend_id = "stub:gpu@cuda"
            self.device_name = "Test GPU"

        def embed_rgb_batch(self, rgbs, *, with_patches=False):
            batch_sizes.append(len(rgbs))
            out = []
            for idx, rgb in enumerate(rgbs):
                vec = np.array([float(rgb.mean()), float(idx + 1), 1.0], dtype=np.float32)
                vec /= np.linalg.norm(vec)
                out.append(DLFeatureBundle(global_emb=vec, patch_embs=None))
            return out

    emb = _BatchStubEmbedder()
    paths = [files["orig"], files["exact"], files["edited"], tmp_path / "missing.png", files["other"]]
    res1 = emb.embed_paths_batch(paths, batch_size=2)
    assert len(res1) == 4
    assert str(tmp_path / "missing.png") not in res1
    assert batch_sizes == [2, 2]
    assert emb.display_backend == "stub:gpu@cuda (Test GPU)"

    # Second call hits internal bundle cache -> 0 extra forward batches
    res2 = emb.embed_paths_batch([files["orig"], files["edited"]], batch_size=2)
    assert len(res2) == 2
    assert batch_sizes == [2, 2]


def test_pipeline_dl_recall_and_exhaustive_flags_are_independent(tmp_path: Path, monkeypatch) -> None:
    """`dl_mode=ALWAYS` must NOT force global DL recall when `dl_recall=False`, and `exhaustive=False` must skip all-pairs."""
    import numpy as np

    import imgdedup.pipeline as pipe_mod
    from imgdedup.models import VerificationResult
    from imgdedup.verify_dl import DLEmbedder, DLFeatureBundle

    img_dir = tmp_path / "distinct"
    img_dir.mkdir()
    # Create 4 visually distinct images (no perceptual hash collisions -> 0 perceptual candidates, 6 all-pairs)
    for idx, seed in enumerate((11, 22, 33, 44)):
        _make_rich_scene(seed=seed).save(img_dir / f"img_{idx}.png")

    batch_calls: list[list[str]] = []
    verify_calls: list[tuple[int, int]] = []

    class _RecallStubEmbedder(DLEmbedder):
        def _ensure_loaded(self) -> None:
            self._initialized = True
            self.backend_id = "stub:giant@cuda"
            self.device_name = "Stub GPU"

        def embed_paths_batch(self, paths, *, with_patches=False, batch_size=None):
            self._ensure_loaded()
            batch_calls.append([str(p) for p in paths])
            # Return identical normalized vectors so find_dl_candidates would match ALL 6 pairs if called
            vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            return {str(p): DLFeatureBundle(global_emb=vec, patch_embs=None) for p in paths}

        def verify_pair(self, rec_a, rec_b, cpu_result):
            self._ensure_loaded()
            verify_calls.append((int(rec_a.id), int(rec_b.id)))
            return VerificationResult(
                id_a=int(rec_a.id),
                id_b=int(rec_b.id),
                is_match=False,
                ambiguous=False,
                verification_path="dl_rejected",
                details={"dl_global_cos": 0.2},
            )

    monkeypatch.setattr(pipe_mod, "dl_backend_status", lambda onnx_model=None, *, model_name="": (True, "stub:giant@cuda"))
    monkeypatch.setattr(pipe_mod, "DLEmbedder", _RecallStubEmbedder)

    db_path = tmp_path / "flags.db"
    with DedupDB(db_path) as db:
        # 1) dl_mode=ALWAYS + dl_recall=False + exhaustive=False -> NO global DL recall, NO all-pairs
        s_off = run_scan(
            [img_dir],
            db,
            dl_mode=DLMode.ALWAYS,
            dl_recall=False,
            exhaustive=False,
        )
        assert batch_calls == []
        assert s_off.dl_recall_candidates == 0
        assert s_off.candidate_pairs == 0

        # 2) dl_mode=ALWAYS + dl_recall=False + exhaustive=True -> all 6 pairs checked, still NO global DL recall
        s_exh = run_scan(
            [img_dir],
            db,
            dl_mode=DLMode.ALWAYS,
            dl_recall=False,
            exhaustive=True,
        )
        assert batch_calls == []
        assert s_exh.dl_recall_candidates == 0
        assert s_exh.candidate_pairs == 6

        # 3) dl_mode=ALWAYS + dl_recall=True + exhaustive=False -> global DL recall runs and produces all 6 DL candidates
        s_rec = run_scan(
            [img_dir],
            db,
            dl_mode=DLMode.ALWAYS,
            dl_recall=True,
            exhaustive=False,
        )
        assert len(batch_calls) == 1
        assert s_rec.dl_recall_candidates == 6
        assert s_rec.candidate_pairs == 6

        # 4) dl_mode=ALWAYS + dl_recall=False STILL cross-checks moderate CPU matches in Stage 4 without global recall
        from imgdedup.models import MatchType

        batch_calls.clear()
        verify_calls.clear()
        monkeypatch.setattr(
            pipe_mod,
            "verify_pair_cpu",
            lambda rec_a, rec_b, cand, **kw: VerificationResult(
                id_a=int(rec_a.id),
                id_b=int(rec_b.id),
                is_match=True,
                ambiguous=False,
                match_type=MatchType.SIMILAR_VARIANT,
                confidence=0.80,
                verification_path="cpu_stub",
                details={},
            ),
        )
        s_mod = run_scan(
            [img_dir],
            db,
            dl_mode=DLMode.ALWAYS,
            dl_recall=False,
            exhaustive=True,
        )
        assert batch_calls == []
        assert s_mod.dl_recall_candidates == 0
        assert len(verify_calls) == 6
        assert s_mod.dl_escalated_pairs == 6
        # Stub returned dl_global_cos=0.2 (< 0.65) -> ALWAYS mode pruned all weak CPU false positives
        assert s_mod.total_groups == 0
