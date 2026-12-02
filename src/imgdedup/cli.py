"""CLI entry point for imgdedup (flag-first, delete-later workflow)."""

from __future__ import annotations

import contextlib
import fnmatch
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import time
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Optional

import typer
from rich.columns import Columns
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from imgdedup import __version__
from imgdedup.db import DedupDB
from imgdedup.io_utils import format_bytes, sanitize_for_terminal, verify_content_hash
from imgdedup.models import DLMode, ImageRecord, MatchType, ReviewStatus, ScanProfile
from imgdedup.pipeline import run_scan
from imgdedup.preview import ImageProtocol, detect_image_protocol
from imgdedup.verify_dl import (
    BEST_DINOV2_MODEL,
    BEST_GPU_DINOV2_MODEL,
    DEFAULT_DINOV2_MODEL,
    DLModelInfo,
    check_dl_device_available,
    dl_backend_status,
    dl_device_info,
    has_gpu_accelerator,
    has_onnxruntime,
    has_torch_timm,
    list_curated_dl_models,
    list_timm_pretrained_models,
    validate_dl_device,
)


class ExportFormat(str, Enum):
    AUTO = "auto"
    SQLITE = "sqlite"
    JSON = "json"


class ScanQuality(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    BEST = "best"
    BEST_GPU = "best-gpu"


class ReviewFilter(str, Enum):
    ALL = "all"
    UNREVIEWED = "unreviewed"
    EDITED_TEXT = "edited_text"
    EXACT = "exact"
    REENCODED = "reencoded"
    FLAGGED = "flagged"


app = typer.Typer(
    name="imgdedup",
    help="Multi-path duplicate & edited-text image detector (flag first, delete later).",
    no_args_is_help=True,
    rich_markup_mode="rich",
    context_settings={"help_option_names": ["-h", "--help"]},
)
console = Console()

_SQLITE_SUFFIXES = frozenset({".db", ".sqlite", ".sqlite3"})


def _esc(val: Any) -> str:
    """Sanitize terminal escapes and escape Rich markup for safe console output."""
    return rich_escape(sanitize_for_terminal(str(val)))


def _q(val: Any) -> str:
    """Shell-quote and Rich-escape a path/argument for safe display in command hints."""
    return _esc(shlex.quote(str(val)))


def default_db_path() -> Path:
    """Return the default XDG cache path for the SQLite state database."""
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    cache_root = Path(xdg_cache).expanduser() if xdg_cache else (Path.home() / ".cache")
    return cache_root / "imgdedup" / "imgdedup.db"


def _resolve_db_path(db: Path | None) -> Path:
    return (db if db is not None else default_db_path()).expanduser().resolve()


def _effective_db(ctx: typer.Context, sub_db: Path | None) -> Path | None:
    """Resolve DB path: explicit subcommand --db overrides global --db / IMGDEDUP_DB."""
    if sub_db is not None:
        return sub_db
    if ctx.obj and isinstance(ctx.obj, dict):
        return ctx.obj.get("db")
    return None


def _cmd_prefix(db: Path | None) -> str:
    return f"imgdedup --db {shlex.quote(str(db))}" if db is not None else "imgdedup"


def _same_or_sidecar_of_db(target: Path, db_path: Path) -> bool:
    """Return True if `target` refers to `db_path` or its SQLite `-wal`/`-shm` sidecars."""
    t_res = target.expanduser().resolve()
    for cand in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        if t_res == cand:
            return True
        if t_res.exists() and cand.exists():
            try:
                if os.path.samefile(t_res, cand):
                    return True
            except OSError:
                pass
    return False


def _is_regular_existing_file(path: Path) -> bool:
    """Return True iff `path` exists as a regular non-symlink file."""
    try:
        st = path.lstat()
    except OSError:
        return False
    return not stat.S_ISLNK(st.st_mode) and stat.S_ISREG(st.st_mode)


def _verify_file_matches_record(
    path: Path,
    rec: ImageRecord,
    *,
    check_hash: bool = True,
) -> tuple[bool, str]:
    """Verify `path` on disk still matches the scanned `ImageRecord` (TOCTOU guard)."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return False, "missing"
    except OSError as exc:
        return False, f"stat error: {exc}"

    if stat.S_ISLNK(st.st_mode):
        return False, "symlink"
    if not stat.S_ISREG(st.st_mode):
        return False, "non-regular file"
    if st.st_size != rec.file_size or st.st_mtime_ns != rec.mtime_ns:
        return False, "modified since scan"
    if check_hash and rec.content_hash:
        if not verify_content_hash(path, rec.content_hash):
            return False, "content hash mismatch since scan"
    return True, "ok"


def _write_manifest_atomic(q_root: Path, entries: list[dict[str, str]]) -> Path:
    """Atomically allocate a collision-free undo manifest JSON file inside `q_root`."""
    payload = json.dumps({"created_at": time.time(), "files": entries}, indent=2)
    ts = int(time.time())
    counter = 0
    while True:
        name = f"undo_manifest_{ts}.json" if counter == 0 else f"undo_manifest_{ts}_{counter}.json"
        cand = q_root / name
        try:
            with cand.open("x", encoding="utf-8") as fh:
                fh.write(payload)
            return cand
        except FileExistsError:
            counter += 1


def _resolve_scan_preset(
    *,
    quality: ScanQuality,
    best: bool = False,
    best_gpu: bool = False,
    dl: DLMode | None,
    dl_recall: bool | None,
    dl_model: str | None,
    allow_rotation: bool | None,
    exhaustive: bool | None,
) -> tuple[ScanQuality, DLMode, bool, str, bool, bool]:
    """Resolve `--quality` / `--best` / `--best-gpu` preset defaults, letting explicit flags override."""
    if best_gpu:
        eff_quality = ScanQuality.BEST_GPU
    elif best:
        eff_quality = ScanQuality.BEST
    else:
        eff_quality = quality

    if eff_quality == ScanQuality.FAST:
        p_dl, p_recall, p_model, p_rot, p_exh = (
            DLMode.OFF,
            False,
            DEFAULT_DINOV2_MODEL,
            False,
            False,
        )
    elif eff_quality == ScanQuality.BEST_GPU:
        p_dl, p_recall, p_model, p_rot, p_exh = (
            DLMode.ALWAYS,
            True,
            BEST_GPU_DINOV2_MODEL,
            True,
            True,
        )
    elif eff_quality == ScanQuality.BEST:
        p_dl, p_recall, p_model, p_rot, p_exh = (
            DLMode.ALWAYS,
            True,
            BEST_DINOV2_MODEL,
            True,
            True,
        )
    else:
        p_dl, p_recall, p_model, p_rot, p_exh = (
            DLMode.AUTO,
            False,
            DEFAULT_DINOV2_MODEL,
            False,
            False,
        )

    return (
        eff_quality,
        dl if dl is not None else p_dl,
        dl_recall if dl_recall is not None else p_recall,
        dl_model if dl_model is not None else p_model,
        allow_rotation if allow_rotation is not None else p_rot,
        exhaustive if exhaustive is not None else p_exh,
    )


def _open_db(
    db_path: Path | None,
    must_exist: bool = False,
    *,
    read_only: bool = False,
) -> DedupDB:
    resolved = _resolve_db_path(db_path)
    if must_exist and not resolved.exists():
        console.print(f"[red]Database not found:[/red] {_esc(resolved)}")
        console.print("Run [bold]imgdedup scan <dir>[/bold] first.")
        raise typer.Exit(code=1)
    return DedupDB(resolved, read_only=read_only)


@app.callback()
def main(
    ctx: typer.Context,
    db: Annotated[
        Optional[Path],
        typer.Option(
            "--db",
            envvar="IMGDEDUP_DB",
            help=(
                "SQLite state/cache database to read from or write to "
                "(default: ~/.cache/imgdedup/imgdedup.db)."
            ),
        ),
    ] = None,
) -> None:
    """Global options shared by imgdedup commands."""
    ctx.ensure_object(dict)
    ctx.obj["db"] = db


@app.command()
def version() -> None:
    """Print imgdedup version."""
    console.print(f"imgdedup {__version__}")


@app.command()
def scan(
    ctx: typer.Context,
    paths: Annotated[
        list[Path],
        typer.Argument(help="One or more directories or image files to scan."),
    ],
    db: Annotated[
        Optional[Path],
        typer.Option("--db", hidden=True),
    ] = None,
    quality: Annotated[
        ScanQuality,
        typer.Option(
            "--quality",
            "-q",
            case_sensitive=False,
            help=(
                "Quality preset: fast (CPU-only) | balanced (CPU + DL auto) | "
                "best (DINOv2-base + DL recall + rotation + exhaustive<=250) | "
                "best-gpu (DINOv2-giant-reg4 on GPU + DL recall + rotation + exhaustive<=250)."
            ),
        ),
    ] = ScanQuality.BALANCED,
    best: Annotated[
        bool,
        typer.Option(
            "--best",
            help="Shorthand for --quality best (maximum CPU/GPU quality).",
        ),
    ] = False,
    best_gpu: Annotated[
        bool,
        typer.Option(
            "--best-gpu",
            help="Shorthand for --quality best-gpu (Giant DINOv2-reg4 on CUDA GPU; use nix develop .#dl-cuda).",
        ),
    ] = False,
    profile: Annotated[
        ScanProfile,
        typer.Option(
            "--profile",
            "-p",
            case_sensitive=False,
            help="Detection profile tuning (auto, meme, manga, general).",
        ),
    ] = ScanProfile.AUTO,
    dl: Annotated[
        Optional[DLMode],
        typer.Option(
            "--dl",
            case_sensitive=False,
            help="Override preset DL verification path: off | auto (uncertain pairs) | always.",
        ),
    ] = None,
    dl_recall: Annotated[
        Optional[bool],
        typer.Option(
            "--dl-recall/--no-dl-recall",
            help="Override preset DL global candidate recall (slower, catches extreme edits).",
        ),
    ] = None,
    dl_model: Annotated[
        Optional[str],
        typer.Option(
            "--dl-model",
            help="Override preset timm model name for DL verification (run 'imgdedup models' to list).",
        ),
    ] = None,
    dl_device: Annotated[
        Optional[str],
        typer.Option(
            "--dl-device",
            help="Device for PyTorch DL inference: auto (CUDA/XPU/MPS -> CPU) | cuda | cpu | mps.",
        ),
    ] = None,
    onnx_model: Annotated[
        Optional[Path],
        typer.Option("--onnx-model", help="Optional local ONNX embedding model path."),
    ] = None,
    allow_rotation: Annotated[
        Optional[bool],
        typer.Option(
            "--allow-rotation/--no-allow-rotation",
            help="Override preset rotation matching during RANSAC alignment.",
        ),
    ] = None,
    exhaustive: Annotated[
        Optional[bool],
        typer.Option(
            "--exhaustive/--no-exhaustive",
            help="Override preset exhaustive all-pairs checking (for small folders <= 250 files).",
        ),
    ] = None,
    recursive: Annotated[
        bool,
        typer.Option("--recursive/--no-recursive", help="Scan subdirectories recursively."),
    ] = True,
    include_hidden: Annotated[
        bool,
        typer.Option("--include-hidden", help="Include hidden files and directories."),
    ] = False,
    prune: Annotated[
        bool,
        typer.Option(
            "--prune/--no-prune",
            help="Prune DB entries for files not present in this scan.",
        ),
    ] = True,
    workers: Annotated[
        Optional[int],
        typer.Option("--workers", "-j", min=1, help="Worker threads for image indexing."),
    ] = None,
    json_out: Annotated[
        Optional[Path],
        typer.Option("--json-out", help="Optional path to write JSON report after scanning."),
    ] = None,
) -> None:
    """Scan images using the multi-path pipeline and record duplicates in SQLite."""
    eff_db = _effective_db(ctx, db)
    db_resolved = _resolve_db_path(eff_db)

    # Validate scan roots exist and are readable BEFORE opening or mutating the database
    for raw_p in paths:
        exp = raw_p.expanduser()
        if not exp.exists():
            console.print(f"[red]Error:[/red] Scan path does not exist: {_esc(raw_p)}")
            raise typer.Exit(code=1)
        if exp.is_symlink() and not exp.is_dir():
            console.print(
                f"[red]Error:[/red] Refusing symlinked file root (pass the real path instead): {_esc(raw_p)}"
            )
            raise typer.Exit(code=1)
        try:
            if exp.is_dir():
                os.listdir(exp)
            else:
                with exp.open("rb"):
                    pass
        except OSError as exc:
            console.print(f"[red]Error:[/red] Cannot read {_esc(raw_p)}: {_esc(exc)}")
            raise typer.Exit(code=1)

    if json_out is not None:
        j_res = json_out.expanduser().resolve()
        if j_res.exists() and j_res.is_dir():
            console.print(f"[red]Error:[/red] --json-out target is a directory: {_esc(j_res)}")
            raise typer.Exit(code=2)
        if _same_or_sidecar_of_db(j_res, db_resolved):
            console.print(
                f"[red]Error:[/red] Refusing to overwrite active SQLite database with JSON: {_esc(j_res)}"
            )
            raise typer.Exit(code=2)

    try:
        req_dev = validate_dl_device(dl_device)
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {_esc(exc)}")
        raise typer.Exit(code=1)

    (
        eff_quality,
        eff_dl,
        eff_dl_recall,
        eff_dl_model,
        eff_allow_rotation,
        eff_exhaustive,
    ) = _resolve_scan_preset(
        quality=quality,
        best=best,
        best_gpu=best_gpu,
        dl=dl,
        dl_recall=dl_recall,
        dl_model=dl_model,
        allow_rotation=allow_rotation,
        exhaustive=exhaustive,
    )

    if eff_dl != DLMode.OFF:
        dl_ok, dl_desc = dl_backend_status(onnx_model, model_name=eff_dl_model)
        if dl_ok and onnx_model is None and req_dev not in ("auto", "cpu"):
            if has_torch_timm():
                dev_ok, dev_err = check_dl_device_available(req_dev)
                if not dev_ok:
                    console.print(f"[red]Error:[/red] {_esc(dev_err)}")
                    raise typer.Exit(code=1)
            elif not has_gpu_accelerator():
                console.print(
                    f"[red]Error:[/red] Requested --dl-device [bold]{_esc(req_dev)}[/bold], "
                    "but no GPU accelerator is available in this PyTorch environment. "
                    "Run inside [bold cyan]nix develop .#dl-cuda[/bold cyan] or pass --dl-device cpu."
                )
                raise typer.Exit(code=1)

        if eff_quality in (ScanQuality.BEST, ScanQuality.BEST_GPU):
            if not dl_ok:
                reason = f" ({_esc(dl_desc)})" if dl_desc and dl_desc != "unavailable" else ""
                shell_hint = (
                    "nix develop .#dl-cuda"
                    if eff_quality == ScanQuality.BEST_GPU
                    else "nix develop .#dl"
                )
                flag_label = "--best-gpu" if eff_quality == ScanQuality.BEST_GPU else "--best"
                console.print(
                    f"[bold yellow]Warning:[/bold yellow] [bold]{flag_label}[/bold] requested, but deep-learning "
                    f"dependencies are unavailable{reason}. Continuing with exhaustive CPU + rotation "
                    f"matching. Run inside [bold cyan]{shell_hint}[/bold cyan] to enable Stage 4 DL."
                )
            elif (
                eff_quality == ScanQuality.BEST_GPU
                and onnx_model is None
                and req_dev == "auto"
                and not has_gpu_accelerator()
            ):
                if dl_model is None:
                    eff_dl_model = BEST_DINOV2_MODEL
                    console.print(
                        "[bold yellow]Warning:[/bold yellow] [bold]--best-gpu[/bold] requested, but no GPU "
                        "accelerator is available in this PyTorch environment. Falling back to "
                        f"[bold]{_esc(BEST_DINOV2_MODEL)}[/bold] on CPU. For NVIDIA CUDA acceleration with "
                        f"[bold]{_esc(BEST_GPU_DINOV2_MODEL)}[/bold], run inside [bold cyan]nix develop .#dl-cuda[/bold cyan]."
                    )
                else:
                    console.print(
                        "[bold yellow]Warning:[/bold yellow] No GPU accelerator detected; running "
                        f"[bold]{_esc(eff_dl_model)}[/bold] on CPU. For NVIDIA CUDA acceleration, run inside "
                        "[bold cyan]nix develop .#dl-cuda[/bold cyan]."
                    )

    with _open_db(eff_db, must_exist=False) as store:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        ) as prog:
            tasks: dict[str, int] = {}

            def _cb(stage: str, current: int, total: int) -> None:
                if stage not in tasks:
                    tasks[stage] = prog.add_task(stage, total=max(total, 1))
                prog.update(tasks[stage], completed=current, total=max(total, 1))

            stats = run_scan(
                paths,
                store,
                recursive=recursive,
                include_hidden=include_hidden,
                prune_missing=prune,
                scan_profile=profile,
                dl_mode=eff_dl,
                dl_recall=eff_dl_recall,
                dl_model=eff_dl_model,
                dl_device=dl_device,
                onnx_model=onnx_model,
                allow_rotation=eff_allow_rotation,
                exhaustive=eff_exhaustive,
                workers=workers,
                progress=_cb,
            )

        summary = store.get_summary()
        if json_out is not None:
            j_res = json_out.expanduser().resolve()
            j_res.parent.mkdir(parents=True, exist_ok=True)
            j_res.write_text(json.dumps(store.export_dict(), indent=2), encoding="utf-8")

    # Display crisp summary
    by_t = summary["groups_by_type"]
    lines = [
        f"[bold]Database:[/bold] {_esc(summary['db_path'])}",
        f"[bold]Scanned:[/bold] {stats.total_files} images "
        f"({stats.indexed_files} newly indexed, {stats.cached_files} cached, {stats.failed_files} failed) "
        f"in [cyan]{stats.elapsed_seconds:.2f}s[/cyan]",
        f"[bold]Pipeline:[/bold] {stats.exact_pairs} exact pairs | "
        f"{stats.candidate_pairs} visual candidates -> {stats.cpu_verified_pairs} CPU verified | "
        f"DL escalated: {stats.dl_escalated_pairs} (confirmed: {stats.dl_confirmed_pairs})",
        f"[bold]Quality:[/bold] {eff_quality.value}  |  [bold]DL Backend:[/bold] {_esc(stats.dl_backend_used)}",
        "",
        f"[bold]Duplicate Groups Found:[/bold] [bold yellow]{stats.total_groups}[/bold yellow]  "
        f"([green]exact={by_t['exact']}[/green], "
        f"[cyan]reencoded={by_t['reencoded']}[/cyan], "
        f"[magenta]edited_text={by_t['edited_text']}[/magenta], "
        f"[yellow]similar_variant={by_t['similar_variant']}[/yellow])",
    ]
    if json_out is not None:
        lines.append(f"[bold]JSON Report:[/bold] {_esc(json_out.expanduser().resolve())}")

    console.print(Panel("\n".join(lines), title="imgdedup scan complete", expand=False))

    if stats.total_groups > 0:
        cmd = _esc(_cmd_prefix(eff_db))
        console.print(
            "Next steps:\n"
            f"  • Interactive TUI review: [bold cyan]{cmd} review[/bold cyan]\n"
            f"  • CLI list groups:        [bold cyan]{cmd} list[/bold cyan]\n"
            f"  • Flag exact copies only: [bold cyan]{cmd} flag --auto-exact[/bold cyan]\n"
            f"  • Preview deletions:      [bold cyan]{cmd} apply[/bold cyan]"
        )


@app.command()
def review(
    ctx: typer.Context,
    db: Annotated[
        Optional[Path],
        typer.Option("--db", hidden=True),
    ] = None,
    filter_mode: Annotated[
        ReviewFilter,
        typer.Option(
            "--filter",
            "-f",
            case_sensitive=False,
            help="Initial group filter: all|unreviewed|edited_text|exact|reencoded|flagged",
        ),
    ] = ReviewFilter.ALL,
    protocol: Annotated[
        ImageProtocol,
        typer.Option(
            "--protocol",
            "-P",
            case_sensitive=False,
            help="Image renderer: auto (Kitty -> Sixel -> Half-block) | kitty | sixel | halfblock.",
        ),
    ] = ImageProtocol.AUTO,
) -> None:
    """Open the interactive Textual TUI to inspect duplicates and flag files."""
    eff_db = _effective_db(ctx, db)
    resolved = _resolve_db_path(eff_db)
    if not resolved.exists():
        console.print(f"[red]Database not found:[/red] {_esc(resolved)}")
        console.print("Run [bold]imgdedup scan <dir>[/bold] first.")
        raise typer.Exit(code=1)

    # Probe terminal capabilities (Kitty TGP -> Sixel -> Half-block) BEFORE Textual grabs stdin
    active_protocol = detect_image_protocol(protocol, allow_probe=True)

    from imgdedup.tui import ReviewApp

    tui = ReviewApp(resolved, initial_filter=filter_mode.value, protocol=active_protocol)
    tui.run()

    with DedupDB(resolved, read_only=True) as store:
        summary = store.get_summary()
        del_count = summary["member_status_counts"]["delete"]
        if del_count > 0:
            cmd = _esc(_cmd_prefix(eff_db))
            console.print(
                f"\n[bold]{del_count}[/bold] file(s) flagged for deletion "
                f"({format_bytes(summary['flagged_delete_bytes'])}). "
                f"Run [bold cyan]{cmd} apply[/bold cyan] to preview or execute."
            )


@app.command()
def status(
    ctx: typer.Context,
    db: Annotated[
        Optional[Path],
        typer.Option("--db", hidden=True),
    ] = None,
) -> None:
    """Show summary of indexed images, duplicate groups, and review flags."""
    eff_db = _effective_db(ctx, db)
    with _open_db(eff_db, must_exist=True, read_only=True) as store:
        s = store.get_summary()

    by_t = s["groups_by_type"]
    sc = s["member_status_counts"]
    table = Table(title=f"imgdedup status ({_esc(s['db_path'])})")
    table.add_column("Metric", style="bold")
    table.add_column("Value")

    table.add_row("Indexed images", str(s["total_images"]))
    table.add_row("Duplicate groups", str(s["total_groups"]))
    table.add_row(
        "Groups by type",
        f"exact={by_t['exact']}  reencoded={by_t['reencoded']}  "
        f"edited_text={by_t['edited_text']}  similar_variant={by_t['similar_variant']}",
    )
    table.add_row(
        "Member flags",
        f"[red]delete={sc['delete']}[/red]  [green]keep={sc['keep']}[/green]  "
        f"[yellow]unreviewed={sc['unreviewed']}[/yellow]  [dim]dismissed={sc['dismissed']}[/dim]",
    )
    table.add_row("Reclaimable (flagged)", format_bytes(s["flagged_delete_bytes"]))
    table.add_row("Last DL backend", _esc(s["last_dl_backend"]))
    console.print(table)


@app.command("list")
def list_groups(
    ctx: typer.Context,
    db: Annotated[
        Optional[Path],
        typer.Option("--db", hidden=True),
    ] = None,
    match_type: Annotated[
        Optional[MatchType],
        typer.Option("--type", "-t", case_sensitive=False, help="Filter by match type."),
    ] = None,
    unreviewed: Annotated[
        bool,
        typer.Option("--unreviewed", help="Only show groups with unreviewed files."),
    ] = False,
    flagged: Annotated[
        bool,
        typer.Option("--flagged", help="Only show groups with files flagged for deletion."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON to stdout."),
    ] = False,
) -> None:
    """List detected duplicate groups and member review flags."""
    eff_db = _effective_db(ctx, db)
    with _open_db(eff_db, must_exist=True, read_only=True) as store:
        groups = store.get_groups(
            match_type=match_type,
            only_unreviewed=unreviewed,
            only_flagged_delete=flagged,
        )
        if as_json:
            payload = [
                {
                    "group_id": g.group_id,
                    "primary_match_type": g.primary_match_type.value,
                    "max_confidence": g.max_confidence,
                    "members": [
                        {
                            "path": m.image.path,
                            "status": m.status.value,
                            "width": m.image.width,
                            "height": m.image.height,
                            "file_size": m.image.file_size,
                            "format": m.image.img_format,
                            "match_type": (
                                m.best_match_type.value if m.best_match_type else None
                            ),
                            "confidence": m.best_confidence,
                            "verification_path": m.verification_path,
                        }
                        for m in g.members
                    ],
                }
                for g in groups
            ]
            print(json.dumps(payload, indent=2))
            return

    if not groups:
        console.print("[dim]No duplicate groups match the filter.[/dim]")
        return

    for g in groups:
        table = Table(
            title=(
                f"Group #{g.group_id} — {g.primary_match_type.value} "
                f"(conf {g.min_confidence:.2f}..{g.max_confidence:.2f})"
            ),
            show_lines=False,
        )
        table.add_column("#", justify="right", style="dim")
        table.add_column("Flag", width=10)
        table.add_column("Path", overflow="fold")
        table.add_column("Res", justify="right")
        table.add_column("Size", justify="right")
        table.add_column("Fmt")
        table.add_column("Engine")

        for idx, m in enumerate(g.members, start=1):
            flag_color = {
                ReviewStatus.DELETE: "bold red",
                ReviewStatus.KEEP: "bold green",
                ReviewStatus.DISMISSED: "dim cyan",
                ReviewStatus.UNREVIEWED: "dim",
            }[m.status]
            table.add_row(
                str(idx),
                f"[{flag_color}]{m.status.value.upper()}[/{flag_color}]",
                _esc(m.image.path),
                f"{m.image.width}x{m.image.height}",
                format_bytes(m.image.file_size),
                _esc(m.image.img_format),
                f"{m.best_match_type.value if m.best_match_type else '-'} ({_esc(m.verification_path)})",
            )
        console.print(table)


@app.command()
def flag(
    ctx: typer.Context,
    db: Annotated[
        Optional[Path],
        typer.Option("--db", hidden=True),
    ] = None,
    delete: Annotated[
        Optional[list[Path]],
        typer.Option("--delete", "-d", help="Flag image path(s) for deletion."),
    ] = None,
    keep: Annotated[
        Optional[list[Path]],
        typer.Option("--keep", "-k", help="Mark image path(s) as KEEP."),
    ] = None,
    clear: Annotated[
        Optional[list[Path]],
        typer.Option("--clear", "-u", help="Clear flag back to unreviewed."),
    ] = None,
    dismiss_group: Annotated[
        Optional[list[int]],
        typer.Option("--dismiss-group", help="Dismiss entire group ID(s) as non-duplicates."),
    ] = None,
    auto_exact: Annotated[
        bool,
        typer.Option(
            "--auto-exact",
            help="Flag byte-identical duplicate copies across all groups (keeps one per hash).",
        ),
    ] = False,
) -> None:
    """Flag or unflag files in the review DB (never deletes files on disk)."""
    eff_db = _effective_db(ctx, db)
    with _open_db(eff_db, must_exist=True) as store:
        changed = 0

        for status_val, path_list in (
            (ReviewStatus.DELETE, delete or []),
            (ReviewStatus.KEEP, keep or []),
            (ReviewStatus.UNREVIEWED, clear or []),
        ):
            for p in path_list:
                resolved = str(p.expanduser().resolve())
                rec = store.get_image_by_path(resolved)
                if rec is None or rec.id is None:
                    console.print(f"[yellow]Not found in DB:[/yellow] {_esc(resolved)}")
                    continue
                store.set_flag(rec.id, status_val)
                console.print(f"Set [bold]{status_val.value}[/bold]: {_esc(resolved)}")
                changed += 1

        for gid in dismiss_group or []:
            n = store.set_group_status(gid, ReviewStatus.DISMISSED)
            console.print(f"Dismissed group #{gid} ({n} files).")
            changed += n

        if auto_exact:
            total_kept, total_flagged = store.flag_all_exact_duplicates()
            console.print(
                f"Auto-flagged exact duplicates: kept [green]{total_kept}[/green], "
                f"flagged [red]{total_flagged}[/red] for deletion."
            )
            changed += total_flagged

        if changed == 0:
            console.print("[dim]No flag changes applied. Pass --delete, --keep, --auto-exact, etc.[/dim]")


@app.command()
def apply(
    ctx: typer.Context,
    db: Annotated[
        Optional[Path],
        typer.Option("--db", hidden=True),
    ] = None,
    execute: Annotated[
        bool,
        typer.Option(
            "--execute",
            help="Actually perform quarantine/deletion. Without this flag, runs a safe dry-run.",
        ),
    ] = False,
    quarantine: Annotated[
        Path,
        typer.Option(
            "--quarantine",
            help="Directory to move flagged files into (reversible via `imgdedup undo`).",
        ),
    ] = Path("_imgdedup_quarantine"),
    permanent: Annotated[
        bool,
        typer.Option(
            "--permanent",
            help="Permanently delete files instead of moving them to quarantine.",
        ),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip interactive confirmation prompt."),
    ] = False,
    allow_delete_all: Annotated[
        bool,
        typer.Option(
            "--allow-delete-all",
            help="Allow deleting all members of a group (disabled by default for safety).",
        ),
    ] = False,
) -> None:
    """Apply previously flagged deletions (dry-run by default; supports quarantine or delete)."""
    eff_db = _effective_db(ctx, db)
    with _open_db(eff_db, must_exist=True) as store:
        groups = store.get_groups()
        to_process: list[tuple[int, Path, ImageRecord]] = []
        blocked_all_flagged: list[int] = []
        blocked_no_survivor: list[int] = []

        for g in groups:
            flagged_members = [m for m in g.members if m.status == ReviewStatus.DELETE]
            if not flagged_members:
                continue
            non_flagged = [m for m in g.members if m.status != ReviewStatus.DELETE]
            if not non_flagged and not allow_delete_all:
                blocked_all_flagged.append(g.group_id)
                continue
            if not allow_delete_all:
                surviving_on_disk = sum(
                    1 for m in non_flagged if _is_regular_existing_file(Path(m.image.path))
                )
                if surviving_on_disk == 0:
                    blocked_no_survivor.append(g.group_id)
                    continue
            for m in flagged_members:
                assert m.image.id is not None
                to_process.append((g.group_id, Path(m.image.path), m.image))

        if blocked_all_flagged:
            console.print(
                f"[bold yellow]Safety guard:[/bold yellow] skipped group(s) {blocked_all_flagged} "
                f"because ALL members are flagged DELETE. Keep at least one file per group "
                f"or pass [bold]--allow-delete-all[/bold]."
            )
        if blocked_no_survivor:
            console.print(
                f"[bold yellow]Safety guard:[/bold yellow] skipped group(s) {blocked_no_survivor} "
                f"because NO unflagged surviving copy exists on disk. Re-scan or verify backups, "
                f"or pass [bold]--allow-delete-all[/bold] to override."
            )

        if not to_process:
            console.print("[dim]No files queued for deletion.[/dim]")
            return

        total_bytes = sum(rec.file_size for _, _, rec in to_process)
        q_root = quarantine.expanduser().resolve()
        action_label = "PERMANENT DELETE" if permanent else f"QUARANTINE -> {_esc(q_root)}"

        table = Table(title=f"Pending actions ({action_label})")
        table.add_column("Group", justify="right")
        table.add_column("File", overflow="fold")
        table.add_column("Size", justify="right")
        for gid, fpath, rec in to_process:
            ok, reason = _verify_file_matches_record(fpath, rec, check_hash=False)
            if ok:
                status_tag = ""
            elif reason == "missing":
                status_tag = " [red](missing on disk)[/red]"
            else:
                status_tag = f" [yellow]({_esc(reason)} — will skip)[/yellow]"
            table.add_row(
                f"#{gid}",
                f"{_esc(fpath)}{status_tag}",
                format_bytes(rec.file_size),
            )
        console.print(table)
        console.print(
            f"Total: [bold red]{len(to_process)}[/bold red] file(s), "
            f"[bold]{format_bytes(total_bytes)}[/bold]."
        )

        if not execute:
            cmd = _esc(_cmd_prefix(eff_db))
            console.print(
                "\n[bold cyan]DRY RUN[/bold cyan] — no files were modified.\n"
                f"Re-run with [bold]{cmd} apply --execute[/bold]"
                + (" --permanent" if permanent else f" --quarantine {_q(quarantine)}")
                + " to apply."
            )
            return

        if not yes:
            confirm_msg = (
                f"PERMANENTLY DELETE {len(to_process)} file(s) ({format_bytes(total_bytes)})?"
                if permanent
                else f"Move {len(to_process)} file(s) ({format_bytes(total_bytes)}) to {sanitize_for_terminal(str(quarantine))}?"
            )
            if not typer.confirm(confirm_msg, default=False):
                console.print("Cancelled.")
                raise typer.Exit(code=0)

        manifest_entries: list[dict[str, str]] = []
        if not permanent:
            q_root.mkdir(parents=True, exist_ok=True)

        applied = 0
        skipped = 0
        manifest_path: Path | None = None
        try:
            for gid, fpath, rec in to_process:
                assert rec.id is not None
                ok, reason = _verify_file_matches_record(fpath, rec, check_hash=True)
                if not ok:
                    if reason == "missing":
                        store.delete_image_record(rec.id)
                    else:
                        console.print(
                            f"[bold yellow]Skipping[/bold yellow] {_esc(fpath)}: "
                            f"{_esc(reason)} (re-scan to update)."
                        )
                        skipped += 1
                    continue

                if permanent:
                    try:
                        fpath.unlink()
                    except OSError as exc:
                        console.print(
                            f"[red]Failed to delete[/red] {_esc(fpath)}: {_esc(exc)}"
                        )
                        skipped += 1
                        continue
                else:
                    if not fpath.is_absolute() or ".." in fpath.parts:
                        console.print(
                            f"[bold yellow]Skipping unsafe path:[/bold yellow] {_esc(fpath)}"
                        )
                        skipped += 1
                        continue
                    rel = fpath.as_posix().lstrip("/")
                    dest = q_root / rel
                    if not dest.resolve(strict=False).is_relative_to(q_root):
                        console.print(
                            f"[bold yellow]Skipping path escaping quarantine root:[/bold yellow] {_esc(fpath)}"
                        )
                        skipped += 1
                        continue
                    try:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        # Collision-free destination naming (handles same-second runs & broken symlinks)
                        if dest.exists() or dest.is_symlink():
                            ts = int(time.time())
                            counter = 0
                            while True:
                                tag = f"_{ts}" if counter == 0 else f"_{ts}_{counter}"
                                cand = dest.with_name(f"{dest.stem}{tag}{dest.suffix}")
                                if not cand.exists() and not cand.is_symlink():
                                    dest = cand
                                    break
                                counter += 1
                        shutil.move(str(fpath), str(dest))
                    except OSError as exc:
                        console.print(
                            f"[red]Failed to quarantine[/red] {_esc(fpath)}: {_esc(exc)}"
                        )
                        skipped += 1
                        continue
                    manifest_entries.append({"original": str(fpath), "quarantined": str(dest)})

                store.delete_image_record(rec.id)
                applied += 1
        finally:
            if not permanent and manifest_entries:
                manifest_path = _write_manifest_atomic(q_root, manifest_entries)

        skip_note = f" (skipped {skipped})" if skipped else ""
        if permanent:
            console.print(f"[green]Permanently deleted {applied} file(s){skip_note}.[/green]")
        elif manifest_path is not None:
            console.print(
                f"[green]Moved {applied} file(s) to quarantine{skip_note}.[/green]\n"
                f"Undo manifest written to: [bold]{_esc(manifest_path)}[/bold]\n"
                f"To restore: [bold cyan]imgdedup undo {_q(manifest_path)}[/bold cyan]"
            )
        else:
            console.print(f"[green]Moved {applied} file(s) to quarantine{skip_note}.[/green]")


@app.command()
def undo(
    manifest: Annotated[
        Path,
        typer.Argument(help="Path to a quarantine undo_manifest_*.json file."),
    ],
) -> None:
    """Restore quarantined files back to their original locations."""
    mpath = manifest.expanduser().resolve()
    if not mpath.is_file():
        console.print(f"[red]Manifest not found:[/red] {_esc(mpath)}")
        raise typer.Exit(code=1)

    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        console.print(f"[red]Failed to parse manifest[/red] {_esc(mpath)}: {_esc(exc)}")
        raise typer.Exit(code=1)

    if not isinstance(data, dict) or not isinstance(data.get("files"), list):
        console.print(f"[red]Invalid manifest format:[/red] {_esc(mpath)}")
        raise typer.Exit(code=1)

    q_root = mpath.parent.resolve()
    restored = 0
    for entry in data["files"]:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("quarantined"), str)
            or not isinstance(entry.get("original"), str)
        ):
            console.print("[yellow]Skipping malformed manifest entry.[/yellow]")
            continue

        src_raw = Path(entry["quarantined"])
        dst = Path(entry["original"])

        if src_raw.is_symlink():
            console.print(
                f"[bold yellow]Refusing symlink in quarantine:[/bold yellow] {_esc(src_raw)}"
            )
            continue
        src = src_raw.resolve(strict=False)
        if not src.is_relative_to(q_root):
            console.print(
                f"[bold yellow]Refusing manifest path outside quarantine dir:[/bold yellow] {_esc(src_raw)}"
            )
            continue
        if not src.is_file():
            console.print(f"[yellow]Missing in quarantine:[/yellow] {_esc(src)}")
            continue
        if not dst.is_absolute() or ".." in dst.parts:
            console.print(
                f"[bold yellow]Refusing unsafe restore destination:[/bold yellow] {_esc(dst)}"
            )
            continue
        if dst.exists() or dst.is_symlink():
            console.print(f"[yellow]Destination already exists, skipping:[/yellow] {_esc(dst)}")
            continue

        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            restored += 1
        except OSError as exc:
            console.print(f"[red]Failed to restore[/red] {_esc(dst)}: {_esc(exc)}")

    console.print(f"[green]Restored {restored} file(s).[/green]")


@app.command()
def export(
    ctx: typer.Context,
    db: Annotated[
        Optional[Path],
        typer.Option("--db", hidden=True),
    ] = None,
    output: Annotated[
        Optional[Path],
        typer.Option(
            "--output",
            "-o",
            help="Destination file path (e.g. snapshot.db for a reloadable SQLite copy, or report.json for JSON).",
        ),
    ] = None,
    fmt: Annotated[
        ExportFormat,
        typer.Option(
            "--format",
            "-F",
            case_sensitive=False,
            help="Export format: auto (.db/.sqlite -> sqlite, else json) | sqlite | json.",
        ),
    ] = ExportFormat.AUTO,
) -> None:
    """Export the active state database (selected via global --db) as a reloadable SQLite snapshot (.db) or JSON report."""
    eff_db = _effective_db(ctx, db)
    db_resolved = _resolve_db_path(eff_db)
    resolved_fmt = fmt
    if resolved_fmt == ExportFormat.AUTO:
        if output is not None and output.suffix.lower() in _SQLITE_SUFFIXES:
            resolved_fmt = ExportFormat.SQLITE
        else:
            resolved_fmt = ExportFormat.JSON

    if resolved_fmt == ExportFormat.SQLITE:
        if output is None:
            console.print("[red]Error:[/red] Pass [bold]-o <path.db>[/bold] when exporting a SQLite database.")
            raise typer.Exit(code=2)
        out_res = output.expanduser().resolve()
        if out_res.exists() and out_res.is_dir():
            console.print(f"[red]Error:[/red] Export destination is a directory: {_esc(out_res)}")
            raise typer.Exit(code=2)
        with _open_db(eff_db, must_exist=True, read_only=True) as store:
            dest = store.backup_to(out_res)
        console.print(
            f"[green]Exported SQLite database to[/green] {_esc(dest)}\n"
            f"Use it directly with: [bold cyan]imgdedup --db {_q(dest)} review[/bold cyan]"
        )
        return

    if output is not None:
        out_res = output.expanduser().resolve()
        if out_res.exists() and out_res.is_dir():
            console.print(f"[red]Error:[/red] Export destination is a directory: {_esc(out_res)}")
            raise typer.Exit(code=2)
        if _same_or_sidecar_of_db(out_res, db_resolved):
            console.print(
                f"[red]Error:[/red] Refusing to overwrite active SQLite database with JSON: {_esc(out_res)}"
            )
            raise typer.Exit(code=2)

    with _open_db(eff_db, must_exist=True, read_only=True) as store:
        payload = json.dumps(store.export_dict(), indent=2)
    if output is not None:
        out_res = output.expanduser().resolve()
        out_res.parent.mkdir(parents=True, exist_ok=True)
        out_res.write_text(payload, encoding="utf-8")
        console.print(f"[green]Exported JSON report to[/green] {_esc(out_res)}")
    else:
        print(payload)


def _make_pager() -> tuple[Any, bool]:
    """Return `(rich.pager.Pager, use_styles)` using `$PAGER` or `less -R`, never invoking a shell."""
    from rich.pager import Pager

    cmd: list[str] | None = None
    pager_env = os.environ.get("PAGER", "").strip()
    if pager_env:
        try:
            parsed = shlex.split(pager_env)
        except ValueError:
            parsed = []
        if parsed and parsed[0] and shutil.which(parsed[0]):
            cmd = parsed

    if cmd is None and shutil.which("less"):
        cmd = ["less", "-R"]

    if cmd is None:

        class _StdoutFallbackPager(Pager):
            def show(self, content: str) -> None:
                sys.stdout.write(content)
                sys.stdout.flush()

        return _StdoutFallbackPager(), False

    use_styles = True
    env = os.environ.copy()
    exe_name = Path(cmd[0]).name
    if exe_name == "less":
        less_flags = env.get("LESS", "")
        if "R" not in less_flags:
            env["LESS"] = f"{less_flags}R"
    elif exe_name == "more":
        use_styles = False

    class _SubprocessPager(Pager):
        def show(self, content: str) -> None:
            try:
                subprocess.run(cmd, input=content, text=True, env=env, check=False)
            except OSError:
                if exe_name != "less" and shutil.which("less"):
                    try:
                        less_env = os.environ.copy()
                        lf = less_env.get("LESS", "")
                        if "R" not in lf:
                            less_env["LESS"] = f"{lf}R"
                        subprocess.run(
                            ["less", "-R"],
                            input=content,
                            text=True,
                            env=less_env,
                            check=False,
                        )
                        return
                    except OSError:
                        pass
                sys.stdout.write(content)
                sys.stdout.flush()

    return _SubprocessPager(), use_styles


def _model_info_to_dict(m: DLModelInfo) -> dict[str, Any]:
    preset_clean = m.preset.rstrip("*") if m.preset != "-" else None
    return {
        "name": m.name,
        "backend": m.backend,
        "preset": preset_clean,
        "is_default": m.name == DEFAULT_DINOV2_MODEL,
        "size": m.size,
        "embed_dim": int(m.embed_dim) if m.embed_dim.isdigit() else None,
        "speed": m.speed,
        "matching": m.matching,
        "recommended": m.recommended,
        "features": m.features,
    }


def _stdout_is_tty() -> bool:
    return bool(sys.stdout.isatty())


def _pager_ctx(enabled: bool) -> Any:
    if not enabled:
        return contextlib.nullcontext()
    pager_obj, use_styles = _make_pager()
    return console.pager(pager=pager_obj, styles=use_styles)


@app.command("models")
def list_models(
    full: Annotated[
        bool,
        typer.Option(
            "--full",
            help=(
                "Show all curated DINOv2 variants (including reg4 & giant) and all installed "
                "timm pretrained models (opens in pager by default on a TTY)."
            ),
        ),
    ] = False,
    search: Annotated[
        Optional[str],
        typer.Option(
            "--search",
            "-s",
            help="Filter available pretrained timm models by glob pattern (e.g. '*dinov3*', '*clip*').",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON to stdout."),
    ] = False,
    pager: Annotated[
        Optional[bool],
        typer.Option(
            "--pager/--no-pager",
            help="Display output in a pager (defaults to auto: enabled for large timm listings on a TTY).",
        ),
    ] = None,
) -> None:
    """List Stage 4 deep-learning models and compare their features/trade-offs."""
    timm_ok = has_torch_timm()
    onnx_ok = has_onnxruntime()
    device_type, gpu_name = dl_device_info() if timm_ok else ("cpu", None)
    env_info = {
        "timm_available": timm_ok,
        "onnx_available": onnx_ok,
        "device": device_type if timm_ok else None,
        "gpu_name": gpu_name,
    }
    is_tty = _stdout_is_tty()

    if search is not None:
        pattern = search if any(ch in search for ch in "*?[") else f"*{search}*"
        curated_matches = [
            m
            for m in list_curated_dl_models(full=True)
            if fnmatch.fnmatch(m.name.lower(), pattern.lower())
        ]
        timm_matches = list_timm_pretrained_models(pattern) if timm_ok else []

        if as_json:
            payload = {
                "environment": env_info,
                "full": full,
                "search": pattern,
                "curated": [_model_info_to_dict(m) for m in curated_matches],
                "timm_models": timm_matches,
            }
            print(json.dumps(payload, indent=2))
            return

        auto_page = timm_ok and len(timm_matches) > 60
        use_pager = (pager if pager is not None else auto_page) and is_tty

        with _pager_ctx(use_pager):
            if timm_ok:
                if not timm_matches:
                    console.print(f"[dim]No pretrained timm models match '{_esc(pattern)}'.[/dim]")
                    return
                console.print(
                    f"[bold]Matching pretrained timm models[/bold] "
                    f"([cyan]{len(timm_matches)}[/cyan] for [bold]{_esc(pattern)}[/bold]):"
                )
                console.print(Columns([_esc(m) for m in timm_matches], equal=False, expand=False))
                return

            if curated_matches:
                for m in curated_matches:
                    console.print(f"  [cyan]{_esc(m.name)}[/cyan] — {_esc(m.features)}")
            else:
                console.print(f"[dim]No curated models match '{_esc(pattern)}'.[/dim]")
            console.print(
                "[yellow]Note:[/yellow] Install DL dependencies ([bold cyan]nix develop .#dl[/bold cyan]) "
                "to search all pretrained timm backbones."
            )
        return

    curated = list_curated_dl_models(full=full)
    extra_timm: list[str] = []
    if full and timm_ok:
        curated_names = {m.name for m in curated if m.backend == "timm"}
        extra_timm = [m for m in list_timm_pretrained_models("*") if m not in curated_names]

    if as_json:
        payload = {
            "environment": env_info,
            "full": full,
            "search": None,
            "curated": [_model_info_to_dict(m) for m in curated],
            "timm_models": extra_timm,
        }
        print(json.dumps(payload, indent=2))
        return

    auto_page = full and timm_ok and bool(extra_timm)
    use_pager = (pager if pager is not None else auto_page) and is_tty

    with _pager_ctx(use_pager):
        title = (
            "Stage 4 Deep-Learning Models (all curated variants)"
            if full
            else "Stage 4 Deep-Learning Models (recommended)"
        )
        table = Table(title=title, show_lines=False)
        table.add_column("Model", style="bold cyan", overflow="fold")
        table.add_column("Preset", no_wrap=True)
        table.add_column("Size", justify="right", no_wrap=True)
        table.add_column("Speed", no_wrap=True)
        table.add_column("Features / Differences", min_width=20)

        for m in curated:
            preset_cell = f"[green]{m.preset}[/green]" if m.preset != "-" else "[dim]-[/dim]"
            table.add_row(
                rich_escape(m.name),
                preset_cell,
                m.size,
                m.speed,
                m.features,
            )
        console.print(table)
        console.print("[dim]* default scan preset (--quality balanced)[/dim]")

        if timm_ok:
            if device_type != "cpu":
                gpu_label = gpu_name or device_type.upper()
                timm_tag = f"[green]available ({device_type.upper()}: {_esc(gpu_label)})[/green]"
            else:
                timm_tag = "[green]available[/green] [dim](CPU only — use nix develop .#dl-cuda for NVIDIA GPU)[/dim]"
        else:
            timm_tag = "[yellow]not installed (use nix develop .#dl or .#dl-cuda)[/yellow]"
        onnx_tag = "[green]available[/green]" if onnx_ok else "[dim]not installed[/dim]"
        console.print(
            f"DL backends in current environment: PyTorch/timm={timm_tag}  |  ONNX Runtime={onnx_tag}"
        )
        console.print(
            "Use with: [bold cyan]imgdedup scan <dir> --dl-model <model>[/bold cyan] "
            "(or [bold cyan]--onnx-model <file.onnx>[/bold cyan])"
        )

        if not full:
            console.print(
                "[dim]Tip: run [bold]imgdedup models --full[/bold] to see all DINOv2 variants "
                "(reg4, giant) and all installed timm models, or "
                "[bold]imgdedup models --search <pattern>[/bold] to filter.[/dim]"
            )
            return

        if not timm_ok:
            console.print(
                "\n[yellow]Note:[/yellow] Run inside [bold cyan]nix develop .#dl[/bold cyan] "
                "to also list all pretrained timm backbones."
            )
            return

        console.print(
            f"\n[bold]All additional pretrained timm backbones[/bold] "
            f"([cyan]{len(extra_timm)}[/cyan] models; ViTs use global+patch tokens, "
            "CNNs use global cosine only; default thresholds are tuned for DINOv2):"
        )
        console.print(Columns([_esc(m) for m in extra_timm], equal=False, expand=False))
