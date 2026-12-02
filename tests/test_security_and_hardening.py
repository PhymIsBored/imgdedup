"""Adversarial security, data-loss safety, and hardening regression tests."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
import stat
from pathlib import Path

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from imgdedup.cli import app
from imgdedup.db import DedupDB
from imgdedup.features import extract_features
from imgdedup.io_utils import (
    MAX_DECODER_BLOCK_BYTES,
    discover_images,
    load_image_rgb,
    sanitize_for_terminal,
)
from imgdedup.models import (
    DLMode,
    DuplicateGroup,
    GroupMember,
    ImageRecord,
    MatchPairRecord,
    MatchType,
    ReviewStatus,
)
from imgdedup.pipeline import run_scan
from imgdedup.preview import (
    clear_preview_caches,
    load_cached_rgb,
    render_side_by_side,
)

runner = CliRunner()


def _make_textured_rgb(seed: int = 1, w: int = 180, h: int = 140) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = (40 + (xx * 180) // w + rng.integers(0, 18, size=(h, w))).clip(0, 255)
    arr[:, :, 1] = (30 + (yy * 170) // h + rng.integers(0, 18, size=(h, w))).clip(0, 255)
    arr[:, :, 2] = (70 + ((xx + yy) * 90) // (w + h)).clip(0, 255)
    arr[25:70, 30:110] = [210, 80, 40]
    arr[80:120, 70:155] = [40, 160, 210]
    return arr


def _write_png(path: Path, rgb: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG")
    return path


def _setup_exact_pair(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    img_dir = tmp_path / "imgs"
    orig = _write_png(img_dir / "a_orig.png", _make_textured_rgb(seed=10))
    dup = img_dir / "b_copy.png"
    shutil.copy2(orig, dup)
    db_path = tmp_path / "state.db"
    res = runner.invoke(app, ["--db", str(db_path), "scan", str(img_dir), "--dl", "off"])
    assert res.exit_code == 0, res.output
    res_f = runner.invoke(
        app,
        ["--db", str(db_path), "flag", "--keep", str(orig), "--delete", str(dup)],
    )
    assert res_f.exit_code == 0, res_f.output
    return img_dir, db_path, orig, dup


# ------------------------------------------------------------------
# F-01: apply TOCTOU protection
# ------------------------------------------------------------------
def test_apply_toctou_blocks_modified_symlink_and_directory(tmp_path: Path) -> None:
    _, db_path, orig, dup = _setup_exact_pair(tmp_path)

    # 1) File modified (different size/mtime) -> must be skipped, NOT deleted
    original_bytes = dup.read_bytes()
    dup.write_bytes(original_bytes + b"NEW_USER_EDITS")
    res = runner.invoke(
        app, ["--db", str(db_path), "apply", "--execute", "--permanent", "-y"]
    )
    assert res.exit_code == 0, res.output
    assert "Skipping" in res.output
    assert dup.exists()
    assert dup.read_bytes() == original_bytes + b"NEW_USER_EDITS"
    with DedupDB(db_path, read_only=True) as db:
        assert db.get_image_by_path(str(dup.resolve())) is not None

    # 2) Same byte length & exact same mtime_ns, but different content -> hash check blocks deletion!
    with DedupDB(db_path, read_only=True) as db:
        rec = db.get_image_by_path(str(dup.resolve()))
        assert rec is not None
        scanned_mtime = rec.mtime_ns
    tampered = bytearray(original_bytes)
    tampered[-1] ^= 0xFF
    dup.write_bytes(bytes(tampered))
    os.utime(dup, ns=(scanned_mtime, scanned_mtime))

    res2 = runner.invoke(
        app, ["--db", str(db_path), "apply", "--execute", "--permanent", "-y"]
    )
    assert res2.exit_code == 0, res2.output
    assert "content hash mismatch" in res2.output
    assert dup.exists()

    # 3) Replaced with a symlink pointing outside -> must be skipped, target untouched!
    external = _write_png(tmp_path / "outside_precious.png", _make_textured_rgb(seed=99))
    dup.unlink()
    dup.symlink_to(external)
    res3 = runner.invoke(
        app, ["--db", str(db_path), "apply", "--execute", "--permanent", "-y"]
    )
    assert res3.exit_code == 0, res3.output
    assert "symlink" in res3.output.lower()
    assert dup.is_symlink()
    assert external.exists()

    # 4) Replaced with a directory -> must be skipped in quarantine mode too!
    dup.unlink()
    dup.mkdir()
    marker = dup / "inside.txt"
    marker.write_text("keep me", encoding="utf-8")
    q_dir = tmp_path / "quarantine"
    res4 = runner.invoke(
        app, ["--db", str(db_path), "apply", "--execute", "--quarantine", str(q_dir), "-y"]
    )
    assert res4.exit_code == 0, res4.output
    assert dup.is_dir() and marker.exists()
    assert orig.exists()


# ------------------------------------------------------------------
# F-02: apply safety guard when unflagged sibling missing on disk
# ------------------------------------------------------------------
def test_apply_safety_guard_blocks_when_unflagged_sibling_missing_on_disk(tmp_path: Path) -> None:
    _, db_path, orig, dup = _setup_exact_pair(tmp_path)

    # Externally remove the KEEP sibling before apply
    orig.unlink()

    res = runner.invoke(
        app, ["--db", str(db_path), "apply", "--execute", "--permanent", "-y"]
    )
    assert res.exit_code == 0, res.output
    assert "Safety guard" in res.output
    assert "NO unflagged surviving copy" in res.output
    # Last surviving copy MUST remain on disk!
    assert dup.exists()


# ------------------------------------------------------------------
# F-03: quarantine collisions, manifest atomicity, mid-batch error & summary msg
# ------------------------------------------------------------------
def test_quarantine_collisions_manifest_atomicity_and_mid_batch_error(
    tmp_path: Path, monkeypatch
) -> None:
    import imgdedup.cli as cli_mod

    img_dir = tmp_path / "imgs"
    orig = _write_png(img_dir / "keep.png", _make_textured_rgb(seed=20))
    dup1 = img_dir / "dup1.png"
    dup2 = img_dir / "dup2.png"
    shutil.copy2(orig, dup1)
    shutil.copy2(orig, dup2)

    db_path = tmp_path / "state.db"
    q_dir = tmp_path / "q"

    assert runner.invoke(app, ["--db", str(db_path), "scan", str(img_dir), "--dl", "off"]).exit_code == 0
    assert (
        runner.invoke(
            app,
            [
                "--db",
                str(db_path),
                "flag",
                "--keep",
                str(orig),
                "--delete",
                str(dup1),
                "--delete",
                str(dup2),
            ],
        ).exit_code
        == 0
    )

    # Pre-seed a colliding destination file AND a same-second timestamped broken symlink!
    fixed_ts = 1_700_000_000
    monkeypatch.setattr(cli_mod.time, "time", lambda: float(fixed_ts))
    rel1 = dup1.resolve().as_posix().lstrip("/")
    existing_dest = q_dir / rel1
    existing_dest.parent.mkdir(parents=True, exist_ok=True)
    existing_dest.write_bytes(b"EARLIER_QUARANTINED_FILE")
    broken_collision = existing_dest.with_name(f"{existing_dest.stem}_{fixed_ts}{existing_dest.suffix}")
    broken_collision.symlink_to(tmp_path / "does_not_exist_target")
    # Also pre-seed an existing undo manifest at the same timestamp!
    preexisting_manifest = q_dir / f"undo_manifest_{fixed_ts}.json"
    preexisting_manifest.write_text('{"created_at": 1, "files": []}', encoding="utf-8")

    # Simulate OSError on the 2nd shutil.move call (mid-batch failure)
    real_move = shutil.move
    call_count = {"n": 0}

    def _flaky_move(src: str, dst: str) -> str:
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise OSError("Simulated disk full on second file")
        return real_move(src, dst)

    monkeypatch.setattr(cli_mod.shutil, "move", _flaky_move)

    res = runner.invoke(
        app,
        ["--db", str(db_path), "apply", "--execute", "--quarantine", str(q_dir), "-y"],
    )
    assert res.exit_code == 0, res.output
    assert "Failed to quarantine" in res.output
    assert "Moved 1 file(s) to quarantine" in res.output

    # Earlier quarantined file and earlier manifest MUST NOT be overwritten!
    assert existing_dest.read_bytes() == b"EARLIER_QUARANTINED_FILE"
    assert broken_collision.is_symlink()
    assert json.loads(preexisting_manifest.read_text(encoding="utf-8")) == {
        "created_at": 1,
        "files": [],
    }
    # Second manifest MUST be flushed for file #1 despite file #2 failing!
    new_manifest = q_dir / f"undo_manifest_{fixed_ts}_1.json"
    assert new_manifest.is_file()
    mdata = json.loads(new_manifest.read_text(encoding="utf-8"))
    assert len(mdata["files"]) == 1
    assert not dup1.exists()
    assert dup2.exists()  # failed move stayed intact on disk

    # Verify quarantine summary message when only a missing file is queued (not "Permanently deleted 0")
    monkeypatch.setattr(cli_mod.shutil, "move", real_move)
    dup2.unlink()
    res_missing = runner.invoke(
        app,
        ["--db", str(db_path), "apply", "--execute", "--quarantine", str(q_dir), "-y"],
    )
    assert res_missing.exit_code == 0, res_missing.output
    assert "Permanently deleted" not in res_missing.output
    assert "Moved 0 file(s) to quarantine" in res_missing.output


# ------------------------------------------------------------------
# F-10: undo manifest path traversal & broken symlink protection
# ------------------------------------------------------------------
def test_undo_rejects_traversal_and_preserves_broken_symlink(tmp_path: Path) -> None:
    q_dir = tmp_path / "quarantine"
    q_dir.mkdir()
    outside_secret = tmp_path / "secret.key"
    outside_secret.write_text("TOP_SECRET", encoding="utf-8")

    # Legit quarantined file whose destination is occupied by a broken symlink
    in_q = q_dir / "photo.png"
    in_q.write_bytes(b"IMGDATA")
    broken_dst = tmp_path / "restore_here.png"
    broken_dst.symlink_to(tmp_path / "nonexistent_target")

    manifest = q_dir / "undo_manifest_1.json"
    manifest.write_text(
        json.dumps(
            {
                "created_at": 1,
                "files": [
                    {"quarantined": str(outside_secret), "original": str(tmp_path / "stolen.key")},
                    {"quarantined": str(in_q), "original": str(broken_dst)},
                ],
            }
        ),
        encoding="utf-8",
    )

    res = runner.invoke(app, ["undo", str(manifest)])
    assert res.exit_code == 0, res.output
    assert "outside quarantine" in res.output.lower()
    assert "Destination already exists" in res.output
    assert outside_secret.exists()
    assert not (tmp_path / "stolen.key").exists()
    assert broken_dst.is_symlink()
    assert in_q.exists()

    # Malformed JSON manifest fails cleanly without uncaught traceback
    bad_manifest = q_dir / "bad.json"
    bad_manifest.write_text("{not valid json", encoding="utf-8")
    res_bad = runner.invoke(app, ["undo", str(bad_manifest)])
    assert res_bad.exit_code == 1
    assert "Failed to parse manifest" in res_bad.output


# ------------------------------------------------------------------
# F-05: discover_images skips symlinks pointing outside scan root
# ------------------------------------------------------------------
def test_discover_images_skips_file_and_directory_symlinks(tmp_path: Path) -> None:
    scan_root = tmp_path / "scan_root"
    outside_dir = tmp_path / "outside"
    real_img = _write_png(scan_root / "real.png", _make_textured_rgb(seed=30))
    ext_img = _write_png(outside_dir / "precious.png", _make_textured_rgb(seed=31))

    (scan_root / "link_to_ext.png").symlink_to(ext_img)
    (scan_root / "broken_link.png").symlink_to(tmp_path / "missing.png")
    (scan_root / "linked_subdir").symlink_to(outside_dir)

    rec_found = discover_images([scan_root], recursive=True)
    nonrec_found = discover_images([scan_root], recursive=False)
    assert rec_found == [real_img.resolve()]
    assert nonrec_found == [real_img.resolve()]


# ------------------------------------------------------------------
# F-06: scan missing/unreadable root never wipes existing SQLite DB
# ------------------------------------------------------------------
def test_scan_missing_or_unreadable_root_preserves_existing_db(tmp_path: Path) -> None:
    img_dir, db_path, orig, dup = _setup_exact_pair(tmp_path)

    # Typo / unmounted root must fail non-zero and NOT prune existing rows or flags
    missing_root = tmp_path / "does_not_exist"
    res = runner.invoke(app, ["--db", str(db_path), "scan", str(missing_root), "--dl", "off"])
    assert res.exit_code != 0
    assert "does not exist" in res.output

    with DedupDB(db_path, read_only=True) as db:
        summary = db.get_summary()
        assert summary["total_images"] == 2
        assert summary["total_groups"] == 1
        assert summary["member_status_counts"]["delete"] == 1
        assert summary["member_status_counts"]["keep"] == 1

    # Unreadable subdirectory during walk -> walk_errors skips pruning
    sub = img_dir / "locked_sub"
    sub.mkdir()
    locked_img = _write_png(sub / "locked.png", _make_textured_rgb(seed=32))
    with DedupDB(db_path) as db:
        run_scan([img_dir], db, dl_mode=DLMode.OFF)
        assert db.get_image_by_path(str(locked_img.resolve())) is not None

    if os.geteuid() != 0:
        sub.chmod(0o000)
        try:
            with DedupDB(db_path) as db:
                run_scan([img_dir], db, dl_mode=DLMode.OFF, prune_missing=True)
                # Because os.walk hit a permission error, locked_img MUST NOT be pruned!
                assert db.get_image_by_path(str(locked_img.resolve())) is not None
        finally:
            sub.chmod(0o755)


# ------------------------------------------------------------------
# F-07 & F-15: auto-exact respects KEEP/DISMISSED flags
# ------------------------------------------------------------------
def test_auto_exact_respects_existing_keep_and_dismissed_flags(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    short_p = _write_png(img_dir / "a.png", _make_textured_rgb(seed=40))
    long_p = img_dir / "deeply_nested" / "very_important_keeper_name.png"
    long_p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(short_p, long_p)

    db_path = tmp_path / "state.db"
    assert runner.invoke(app, ["--db", str(db_path), "scan", str(img_dir), "--dl", "off"]).exit_code == 0
    # User explicitly marks the longer path as KEEP
    assert runner.invoke(app, ["--db", str(db_path), "flag", "--keep", str(long_p)]).exit_code == 0

    res = runner.invoke(app, ["--db", str(db_path), "flag", "--auto-exact"])
    assert res.exit_code == 0, res.output

    with DedupDB(db_path, read_only=True) as db:
        g = db.get_groups()[0]
        statuses = {Path(m.image.path).name: m.status for m in g.members}
        assert statuses["very_important_keeper_name.png"] == ReviewStatus.KEEP
        assert statuses["a.png"] == ReviewStatus.DELETE

        # Dismiss the entire group -> subsequent auto-exact must NOT downgrade DISMISSED to DELETE
    with DedupDB(db_path) as db:
        db.set_group_status(1, ReviewStatus.DISMISSED)
        kept, flagged = db.flag_all_exact_duplicates()
        assert (kept, flagged) == (0, 0)
        g2 = db.get_groups()[0]
        assert all(m.status == ReviewStatus.DISMISSED for m in g2.members)

        # Prior DELETE on shorter path + UNREVIEWED on longer path -> preserves DELETE on shorter path
        db.set_group_status(1, ReviewStatus.UNREVIEWED)
        short_rec = db.get_image_by_path(str(short_p.resolve()))
        assert short_rec is not None and short_rec.id is not None
        db.set_flag(short_rec.id, ReviewStatus.DELETE)
        kept2, flagged2 = db.flag_all_exact_duplicates()
        assert (kept2, flagged2) == (1, 1)
        g3 = db.get_groups()[0]
        statuses3 = {Path(m.image.path).name: m.status for m in g3.members}
        assert statuses3["very_important_keeper_name.png"] == ReviewStatus.KEEP
        assert statuses3["a.png"] == ReviewStatus.DELETE


# ------------------------------------------------------------------
# F-08: rescanning modified file invalidates stale DL embeddings & review flags
# ------------------------------------------------------------------
def test_rescan_modified_file_invalidates_stale_dl_embeddings_and_flags(tmp_path: Path) -> None:
    img_dir, db_path, orig, dup = _setup_exact_pair(tmp_path)

    with DedupDB(db_path) as db:
        rec = db.get_image_by_path(str(dup.resolve()))
        assert rec is not None and rec.id is not None
        dup_id = rec.id
        db.upsert_dl_embedding(dup_id, "test:model", np.ones(16, dtype=np.float32))
        db.commit()
        assert dup_id in db.get_dl_embeddings([dup_id], "test:model")

    # Replace dup on disk with a completely different image
    _write_png(dup, _make_textured_rgb(seed=777, w=220, h=160))
    os.utime(dup, ns=(rec.mtime_ns + 5_000_000_000, rec.mtime_ns + 5_000_000_000))

    with DedupDB(db_path) as db:
        run_scan([img_dir], db, dl_mode=DLMode.OFF)
        # Stale DL embedding and stale DELETE flag MUST both be cleared!
        assert db.get_dl_embeddings([dup_id], "test:model") == {}
        row = db.conn.execute("SELECT status FROM review_flags WHERE image_id = ?", (dup_id,)).fetchone()
        assert row is None


# ------------------------------------------------------------------
# F-09 & F-13: hostile filenames (Rich markup + ANSI escapes) & safe xdg-open
# ------------------------------------------------------------------
def test_hostile_filenames_markup_and_ansi_escapes_in_cli_and_tui(
    tmp_path: Path, monkeypatch
) -> None:
    import imgdedup.tui as tui_mod
    from imgdedup.tui import ReviewApp

    img_dir = tmp_path / "imgs"
    base = _make_textured_rgb(seed=50)
    # Filenames containing closing Rich markup tags AND raw ANSI/OSC escape sequences
    p1 = _write_png(img_dir / "img[/bold].png", base)
    p2 = img_dir / "evil[red]\x1b[31m\x1b]52;c;ZGF0YQ==\x07.png"
    shutil.copy2(p1, p2)

    db_path = tmp_path / "db[bold].db"
    assert (
        runner.invoke(app, ["--db", str(db_path), "scan", str(img_dir), "--dl", "off"]).exit_code
        == 0
    )

    res_list = runner.invoke(app, ["--db", str(db_path), "list"], env={"COLUMNS": "200"})
    assert res_list.exit_code == 0, res_list.output
    assert "\x1b]52;" not in res_list.output
    assert "img[/bold].png" in res_list.output

    assert runner.invoke(app, ["--db", str(db_path), "flag", "--delete", str(p2)]).exit_code == 0
    res_apply = runner.invoke(app, ["--db", str(db_path), "apply"], env={"COLUMNS": "200"})
    assert res_apply.exit_code == 0, res_apply.output
    assert "\x1b]52;" not in res_apply.output

    # Verify sanitize_for_terminal strips CSI/OSC and escapes bare control chars
    assert "\x1b" not in sanitize_for_terminal("a\x1b[1A\x1b[2Kb\x1b]0;title\x07c\x9bd\ne")
    assert "\\n" in sanitize_for_terminal("line1\nline2")

    # TUI test: pressing s, a, v, o must NEVER raise MarkupError, and Popen gets hardened kwargs
    spawned: list[tuple[list[str], dict]] = []

    class _FakeProc:
        def poll(self):
            return 0

    def _fake_popen(cmd, **kwargs):
        spawned.append((list(cmd), dict(kwargs)))
        return _FakeProc()

    monkeypatch.setattr(tui_mod.subprocess, "Popen", _fake_popen)

    async def _run_tui() -> None:
        tui = ReviewApp(db_path)
        async with tui.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press("tab", "s", "a", "v", "v", "o")
            await pilot.pause()
            # Also verify _spawn_viewer refuses symlinks and non-image files
            sym = tmp_path / "sym.png"
            sym.symlink_to(p1)
            txt = tmp_path / "notes.txt"
            txt.write_text("hi", encoding="utf-8")
            before = len(spawned)
            tui._spawn_viewer([str(sym), str(txt), "https://example.com"])
            assert len(spawned) == before

    asyncio.run(_run_tui())
    assert len(spawned) >= 1
    for cmd, kw in spawned:
        assert cmd[0] == "xdg-open"
        assert cmd[1].startswith("/")
        assert kw.get("stdin") == tui_mod.subprocess.DEVNULL
        assert kw.get("start_new_session") is True


# ------------------------------------------------------------------
# F-04: $PAGER command injection & malformed quote safety
# ------------------------------------------------------------------
def test_pager_blocks_shell_injection_and_unmatched_quotes(tmp_path: Path, monkeypatch) -> None:
    import imgdedup.cli as cli_mod

    marker = tmp_path / "pwned_marker"
    monkeypatch.setattr(cli_mod.shutil, "which", lambda _name: None)

    # 1) Shell injection payload in $PAGER must NEVER execute via shell=True / SystemPager
    monkeypatch.setenv("PAGER", f"nonexistent_pager_xyz; touch {marker}")
    pager_obj, _ = cli_mod._make_pager()
    pager_obj.show("safe content\n")
    assert not marker.exists()

    # 2) Malformed unbalanced quotes must NOT raise ValueError
    monkeypatch.setenv("PAGER", 'less -R "unclosed')
    pager_obj2, _ = cli_mod._make_pager()
    pager_obj2.show("still safe\n")

    # 3) Empty quoted string must NOT crash
    monkeypatch.setenv("PAGER", '""')
    pager_obj3, _ = cli_mod._make_pager()
    pager_obj3.show("also safe\n")


# ------------------------------------------------------------------
# F-12 & F-15: export DB clobber protection, atomic backup_to, read-only DB
# ------------------------------------------------------------------
def test_export_refuses_db_clobber_atomic_backup_and_readonly_db(
    tmp_path: Path, monkeypatch
) -> None:
    img_dir, db_path, _, _ = _setup_exact_pair(tmp_path)

    # 1) Refuses overwriting active SQLite DB with JSON (export and scan --json-out)
    res_exp = runner.invoke(
        app, ["--db", str(db_path), "export", "-F", "json", "-o", str(db_path)]
    )
    assert res_exp.exit_code == 2
    assert "Refusing to overwrite" in res_exp.output

    res_scan_json = runner.invoke(
        app,
        ["--db", str(db_path), "scan", str(img_dir), "--dl", "off", "--json-out", str(db_path)],
    )
    assert res_scan_json.exit_code == 2
    assert "Refusing to overwrite" in res_scan_json.output

    # Refuses directory output target cleanly
    out_dir = tmp_path / "adir"
    out_dir.mkdir()
    assert (
        runner.invoke(app, ["--db", str(db_path), "export", "-F", "sqlite", "-o", str(out_dir)]).exit_code
        == 2
    )

    # DB is still valid SQLite
    with DedupDB(db_path, read_only=True) as db:
        assert db.get_summary()["total_images"] == 2

    # 2) Atomic backup_to preserves existing destination file if backup fails mid-way
    snap = tmp_path / "existing_backup.db"
    snap.write_bytes(b"PREVIOUS_BACKUP_CONTENTS")
    with DedupDB(db_path, read_only=True) as db:
        orig_connect = sqlite3.connect

        def _failing_connect(target, *args, **kwargs):
            conn = orig_connect(target, *args, **kwargs)
            conn.close()
            raise sqlite3.OperationalError("Simulated disk full during backup")

        with monkeypatch.context() as mp:
            mp.setattr("imgdedup.db.sqlite3.connect", _failing_connect)
            try:
                db.backup_to(snap)
                assert False, "Expected sqlite3.OperationalError"
            except sqlite3.OperationalError:
                pass
    assert snap.read_bytes() == b"PREVIOUS_BACKUP_CONTENTS"

    # 3) Read-only DB (chmod 444): status, list, export JSON, and export SQLite all work!
    if os.geteuid() != 0:
        db_path.chmod(0o444)
        try:
            assert runner.invoke(app, ["--db", str(db_path), "status"]).exit_code == 0
            assert runner.invoke(app, ["--db", str(db_path), "list"]).exit_code == 0
            r_json = runner.invoke(app, ["--db", str(db_path), "export", "-F", "json"])
            assert r_json.exit_code == 0, r_json.output
            assert json.loads(r_json.stdout)["summary"]["total_images"] == 2
            ro_copy = tmp_path / "ro_copy.db"
            r_sql = runner.invoke(app, ["--db", str(db_path), "export", "-o", str(ro_copy)])
            assert r_sql.exit_code == 0, r_sql.output
            assert ro_copy.is_file()
        finally:
            db_path.chmod(0o644)


# ------------------------------------------------------------------
# F-11: 16-bit image decoding, decodermaxblock cap & pixel limit
# ------------------------------------------------------------------
def test_16bit_image_decoding_decodermaxblock_cap_and_pixel_limit(
    tmp_path: Path, monkeypatch
) -> None:
    import imgdedup.io_utils as io_mod

    # Create two distinct 16-bit grayscale PNGs with values across 512..65535
    # (old Pillow convert("RGB") clamped all values > 255 to 255, turning both solid white!)
    h, w = 128, 128
    rng1 = np.random.default_rng(11)
    rng2 = np.random.default_rng(22)
    yy, xx = np.mgrid[0:h, 0:w]
    img16_a = (1000 + (xx * 50000) // w + rng1.integers(0, 6000, size=(h, w))).astype(np.uint16)
    img16_a[20:60, 20:90] = 58000
    img16_b = (1000 + (yy * 50000) // h + rng2.integers(0, 6000, size=(h, w))).astype(np.uint16)
    img16_b[60:110, 40:115] = 4000
    p_x = tmp_path / "img16_a.png"
    p_y = tmp_path / "img16_b.png"
    Image.fromarray(img16_a).save(p_x, format="PNG")
    Image.fromarray(img16_b).save(p_y, format="PNG")
    # Confirm Pillow reads them back as 16-bit ('I;16')
    with Image.open(p_x) as check_im:
        assert check_im.mode.startswith("I;16")

    rgb_x, rw, rh, _ = load_image_rgb(p_x)
    rgb_y, _, _, _ = load_image_rgb(p_y)
    assert (rw, rh) == (w, h)
    assert rgb_x.dtype == np.uint8 and rgb_x.shape == (h, w, 3)
    # Must preserve real tonal range (NOT clamped to solid 255 white!)
    assert int(rgb_x.min()) < 30
    assert int(rgb_x.max()) > 210
    assert 70 < float(rgb_x.mean()) < 190
    fx = extract_features(rgb_x)
    fy = extract_features(rgb_y)
    assert fx.phash_full != 0
    assert fx.phash_full != fy.phash_full

    # Pixel limit rejects oversized images cleanly without falling through to OpenCV
    monkeypatch.setattr(io_mod, "MAX_IMAGE_PIXELS", 4096)
    try:
        load_image_rgb(p_x)
        assert False, "Expected ValueError for pixel limit"
    except ValueError as exc:
        assert "pixel limit" in str(exc).lower()

    assert MAX_DECODER_BLOCK_BYTES == 64 * 1024 * 1024


# ------------------------------------------------------------------
# F-14: DL CUDA OOM backoff, offline circuit breaker, device validation & ONNX
# ------------------------------------------------------------------
def test_dl_oom_backoff_offline_circuit_breaker_device_validation_and_onnx(
    tmp_path: Path, monkeypatch
) -> None:
    import imgdedup.cli as cli_mod
    from imgdedup.verify_dl import (
        DLEmbedder,
        DLFeatureBundle,
        _onnx_backend_id,
        dl_backend_status,
        validate_dl_device,
    )

    # 1) CUDA OOM backoff halves batch size down until it succeeds and remembers _max_batch_size
    attempted_sizes: list[int] = []

    class _OOMStubEmbedder(DLEmbedder):
        def _ensure_loaded(self) -> None:
            self._initialized = True
            self.backend_id = "stub:oom@cuda"

        def _embed_rgb_batch_once(self, rgbs, *, with_patches=False):
            attempted_sizes.append(len(rgbs))
            if len(rgbs) > 2:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return [
                DLFeatureBundle(global_emb=np.array([1.0, 0.0], dtype=np.float32), patch_embs=None)
                for _ in rgbs
            ]

    oom_emb = _OOMStubEmbedder()
    rgbs = [_make_textured_rgb(seed=i, w=32, h=32) for i in range(5)]
    out = oom_emb.embed_rgb_batch(rgbs)
    assert len(out) == 5
    assert attempted_sizes == [5, 2, 2, 1]
    assert oom_emb._max_batch_size == 2

    # 2) Sticky offline circuit breaker: _load_backend only invoked ONCE across repeated calls
    load_attempts = {"n": 0}

    class _OfflineEmbedder(DLEmbedder):
        def _load_backend(self) -> None:
            load_attempts["n"] += 1
            self.device_name = "Test GPU"
            raise OSError("HuggingFace Hub offline")

    off = _OfflineEmbedder()
    for _ in range(3):
        try:
            off._ensure_loaded()
        except (OSError, RuntimeError):
            pass
    assert load_attempts["n"] == 1
    assert off.display_backend == ""

    # 3) Explicit --dl-device cuda without GPU fails cleanly (exit 1), and bogus device fails cleanly
    img_dir = tmp_path / "imgs"
    _write_png(img_dir / "one.png", _make_textured_rgb(seed=60))
    db_path = tmp_path / "dl.db"

    assert validate_dl_device("cuda:0") == "cuda:0"
    monkeypatch.setattr(cli_mod, "dl_backend_status", lambda onnx_model=None, *, model_name="": (True, f"timm:{model_name}"))
    monkeypatch.setattr(cli_mod, "has_torch_timm", lambda: False)
    monkeypatch.setattr(cli_mod, "has_gpu_accelerator", lambda: False)

    res_cuda = runner.invoke(
        app, ["--db", str(db_path), "scan", str(img_dir), "--best-gpu", "--dl-device", "cuda"]
    )
    assert res_cuda.exit_code == 1
    assert "no GPU accelerator" in res_cuda.output

    res_bad_dev = runner.invoke(
        app, ["--db", str(db_path), "scan", str(img_dir), "--dl-device", "quantum0"]
    )
    assert res_bad_dev.exit_code == 1
    assert "Unsupported --dl-device" in res_bad_dev.output

    # 4) ONNX status checks is_file() and _onnx_backend_id changes when model file changes
    assert dl_backend_status(tmp_path)[0] is False  # directory, not file
    onnx_f = tmp_path / "embed.onnx"
    onnx_f.write_bytes(b"v1")
    id1 = _onnx_backend_id(onnx_f)
    onnx_f.write_bytes(b"version_2_longer")
    id2 = _onnx_backend_id(onnx_f)
    assert id1 != id2


# ------------------------------------------------------------------
# F-16 & F-18: CLI option validation, narrow half-block, cache size key & group recompute
# ------------------------------------------------------------------
def test_cli_validation_narrow_halfblock_and_partial_delete_group_metadata(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    p1 = _write_png(img_dir / "p1.png", _make_textured_rgb(seed=70))
    p2 = _write_png(img_dir / "p2.png", _make_textured_rgb(seed=71))

    # --workers 0 rejected; review --filter invalid rejected
    assert runner.invoke(app, ["scan", str(img_dir), "--workers", "0"]).exit_code != 0
    assert runner.invoke(app, ["review", "--filter", "not_a_filter"]).exit_code != 0

    # Narrow half-block never overflows requested cols
    clear_preview_caches()
    rendered = render_side_by_side(p1, p2, cols=18, rows=8)
    for line in rendered.plain.splitlines():
        assert len(line) <= 18

    # Preview cache returns read-only arrays and invalidates when size changes with same mtime_ns
    arr1 = load_cached_rgb(p1, max_dim=128)
    assert arr1.flags.writeable is False
    st_before = p1.stat()
    _write_png(p1, _make_textured_rgb(seed=72, w=200, h=150))
    os.utime(p1, ns=(st_before.st_mtime_ns, st_before.st_mtime_ns))
    arr2 = load_cached_rgb(p1, max_dim=128)
    assert arr2.shape != arr1.shape or not np.array_equal(arr1, arr2)

    # Partial delete in 3-member group recomputes groups.primary_match_type cleanly
    db_path = tmp_path / "partial.db"
    with DedupDB(db_path) as db:
        id1 = db.upsert_image(ImageRecord(id=None, path=str(p1), file_size=100, mtime_ns=1, width=10, height=10))
        id2 = db.upsert_image(ImageRecord(id=None, path=str(p2), file_size=100, mtime_ns=1, width=10, height=10))
        id3 = db.upsert_image(ImageRecord(id=None, path=str(tmp_path / "p3.png"), file_size=120, mtime_ns=1, width=10, height=10))
        db.commit()
        r1 = db.get_image_by_id(id1)
        r2 = db.get_image_by_id(id2)
        r3 = db.get_image_by_id(id3)
        assert r1 and r2 and r3
        pairs = [
            MatchPairRecord(id1, id2, MatchType.EXACT, 1.0, "exact_hash", {}),
            MatchPairRecord(id1, id3, MatchType.EDITED_TEXT, 0.85, "cpu_patch", {}),
        ]
        grp = DuplicateGroup(
            group_id=1,
            primary_match_type=MatchType.EDITED_TEXT,
            max_confidence=1.0,
            min_confidence=0.85,
            members=[
                GroupMember(r1, ReviewStatus.UNREVIEWED),
                GroupMember(r2, ReviewStatus.UNREVIEWED),
                GroupMember(r3, ReviewStatus.UNREVIEWED),
            ],
            pairs=pairs,
        )
        db.replace_matches_and_groups(pairs, [grp])
        # Delete id3 (the edited_text member) -> group must update to EXACT with conf 1.0..1.0!
        db.delete_image_record(id3)
        remaining = db.get_groups()
        assert len(remaining) == 1
        assert remaining[0].primary_match_type == MatchType.EXACT
        assert remaining[0].min_confidence == 1.0
        assert remaining[0].max_confidence == 1.0
