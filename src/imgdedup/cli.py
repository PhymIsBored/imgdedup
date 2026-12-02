"""CLI entry point for imgdedup (flag-first, delete-later workflow)."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Annotated, Optional

import typer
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
from imgdedup.io_utils import format_bytes
from imgdedup.models import DLMode, MatchType, ReviewStatus, ScanProfile
from imgdedup.pipeline import run_scan
from imgdedup.preview import ImageProtocol, detect_image_protocol
from imgdedup.verify_dl import DEFAULT_DINOV2_MODEL

app = typer.Typer(
    name="imgdedup",
    help="Multi-path duplicate & edited-text image detector (flag first, delete later).",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()

DEFAULT_DB = Path(".imgdedup.db")


def _open_db(db_path: Path, must_exist: bool = False) -> DedupDB:
    resolved = db_path.expanduser().resolve()
    if must_exist and not resolved.exists():
        console.print(f"[red]Database not found:[/red] {resolved}")
        console.print("Run [bold]imgdedup scan <dir>[/bold] first.")
        raise typer.Exit(code=1)
    return DedupDB(resolved)


@app.command()
def version() -> None:
    """Print imgdedup version."""
    console.print(f"imgdedup {__version__}")


@app.command()
def scan(
    paths: Annotated[
        list[Path],
        typer.Argument(help="One or more directories or image files to scan."),
    ],
    db: Annotated[
        Path,
        typer.Option("--db", help="Path to SQLite state/cache database."),
    ] = DEFAULT_DB,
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
        DLMode,
        typer.Option(
            "--dl",
            case_sensitive=False,
            help="Deep-learning verification path: off | auto (uncertain pairs) | always.",
        ),
    ] = DLMode.AUTO,
    dl_recall: Annotated[
        bool,
        typer.Option(
            "--dl-recall/--no-dl-recall",
            help="Also use DL embeddings for global candidate recall (slower, catches extreme edits).",
        ),
    ] = False,
    dl_model: Annotated[
        str,
        typer.Option("--dl-model", help="timm model name for DL verification."),
    ] = DEFAULT_DINOV2_MODEL,
    onnx_model: Annotated[
        Optional[Path],
        typer.Option("--onnx-model", help="Optional local ONNX embedding model path."),
    ] = None,
    allow_rotation: Annotated[
        bool,
        typer.Option("--allow-rotation", help="Allow rotated matches during RANSAC alignment."),
    ] = False,
    exhaustive: Annotated[
        bool,
        typer.Option(
            "--exhaustive",
            help="Check all pairs directly without hash pruning (for small folders <= 250 files).",
        ),
    ] = False,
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
        typer.Option("--workers", "-j", help="Worker threads for image indexing."),
    ] = None,
    json_out: Annotated[
        Optional[Path],
        typer.Option("--json-out", help="Optional path to write JSON report after scanning."),
    ] = None,
) -> None:
    """Scan images using the multi-path pipeline and record duplicates in SQLite."""
    with _open_db(db, must_exist=False) as store:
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
                dl_mode=dl,
                dl_recall=dl_recall,
                dl_model=dl_model,
                onnx_model=onnx_model,
                allow_rotation=allow_rotation,
                exhaustive=exhaustive,
                workers=workers,
                progress=_cb,
            )

        summary = store.get_summary()
        if json_out is not None:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(store.export_dict(), indent=2), encoding="utf-8")

    # Display crisp summary
    by_t = summary["groups_by_type"]
    lines = [
        f"[bold]Database:[/bold] {summary['db_path']}",
        f"[bold]Scanned:[/bold] {stats.total_files} images "
        f"({stats.indexed_files} newly indexed, {stats.cached_files} cached, {stats.failed_files} failed) "
        f"in [cyan]{stats.elapsed_seconds:.2f}s[/cyan]",
        f"[bold]Pipeline:[/bold] {stats.exact_pairs} exact pairs | "
        f"{stats.candidate_pairs} visual candidates -> {stats.cpu_verified_pairs} CPU verified | "
        f"DL escalated: {stats.dl_escalated_pairs} (confirmed: {stats.dl_confirmed_pairs})",
        f"[bold]DL Backend:[/bold] {stats.dl_backend_used}",
        "",
        f"[bold]Duplicate Groups Found:[/bold] [bold yellow]{stats.total_groups}[/bold yellow]  "
        f"([green]exact={by_t['exact']}[/green], "
        f"[cyan]reencoded={by_t['reencoded']}[/cyan], "
        f"[magenta]edited_text={by_t['edited_text']}[/magenta], "
        f"[yellow]similar_variant={by_t['similar_variant']}[/yellow])",
    ]
    if json_out is not None:
        lines.append(f"[bold]JSON Report:[/bold] {json_out.resolve()}")

    console.print(Panel("\n".join(lines), title="imgdedup scan complete", expand=False))

    if stats.total_groups > 0:
        console.print(
            "Next steps:\n"
            f"  • Interactive TUI review: [bold cyan]imgdedup review --db {db}[/bold cyan]\n"
            f"  • CLI list groups:        [bold cyan]imgdedup list --db {db}[/bold cyan]\n"
            f"  • Flag exact copies only: [bold cyan]imgdedup flag --auto-exact --db {db}[/bold cyan]\n"
            f"  • Preview deletions:      [bold cyan]imgdedup apply --db {db}[/bold cyan]"
        )


@app.command()
def review(
    db: Annotated[Path, typer.Option("--db", help="Path to SQLite database.")] = DEFAULT_DB,
    filter_mode: Annotated[
        str,
        typer.Option(
            "--filter",
            "-f",
            help="Initial group filter: all|unreviewed|edited_text|exact|reencoded|flagged",
        ),
    ] = "all",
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
    resolved = db.expanduser().resolve()
    if not resolved.exists():
        console.print(f"[red]Database not found:[/red] {resolved}")
        console.print("Run [bold]imgdedup scan <dir>[/bold] first.")
        raise typer.Exit(code=1)

    # Probe terminal capabilities (Kitty TGP -> Sixel -> Half-block) BEFORE Textual grabs stdin
    active_protocol = detect_image_protocol(protocol, allow_probe=True)

    from imgdedup.tui import ReviewApp

    tui = ReviewApp(resolved, initial_filter=filter_mode, protocol=active_protocol)
    tui.run()

    with DedupDB(resolved) as store:
        summary = store.get_summary()
        del_count = summary["member_status_counts"]["delete"]
        if del_count > 0:
            console.print(
                f"\n[bold]{del_count}[/bold] file(s) flagged for deletion "
                f"({format_bytes(summary['flagged_delete_bytes'])}). "
                f"Run [bold cyan]imgdedup apply --db {db}[/bold cyan] to preview or execute."
            )


@app.command()
def status(
    db: Annotated[Path, typer.Option("--db", help="Path to SQLite database.")] = DEFAULT_DB,
) -> None:
    """Show summary of indexed images, duplicate groups, and review flags."""
    with _open_db(db, must_exist=True) as store:
        s = store.get_summary()

    by_t = s["groups_by_type"]
    sc = s["member_status_counts"]
    table = Table(title=f"imgdedup status ({s['db_path']})")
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
    table.add_row("Last DL backend", str(s["last_dl_backend"]))
    console.print(table)


@app.command("list")
def list_groups(
    db: Annotated[Path, typer.Option("--db", help="Path to SQLite database.")] = DEFAULT_DB,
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
    with _open_db(db, must_exist=True) as store:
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
                            "recommended_keep": m.recommended_keep,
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
        table.add_column("Flag", width=10)
        table.add_column("Path", overflow="fold")
        table.add_column("Res", justify="right")
        table.add_column("Size", justify="right")
        table.add_column("Fmt")
        table.add_column("Engine")

        for m in g.members:
            flag_color = {
                ReviewStatus.DELETE: "bold red",
                ReviewStatus.KEEP: "bold green",
                ReviewStatus.DISMISSED: "dim cyan",
                ReviewStatus.UNREVIEWED: "dim",
            }[m.status]
            star = "★ " if m.recommended_keep else "  "
            table.add_row(
                f"[{flag_color}]{m.status.value.upper()}[/{flag_color}]",
                f"{star}{rich_escape(m.image.path)}",
                f"{m.image.width}x{m.image.height}",
                format_bytes(m.image.file_size),
                m.image.img_format,
                f"{m.best_match_type.value if m.best_match_type else '-'} ({m.verification_path})",
            )
        console.print(table)


@app.command()
def flag(
    db: Annotated[Path, typer.Option("--db", help="Path to SQLite database.")] = DEFAULT_DB,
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
    keep_recommended: Annotated[
        Optional[list[int]],
        typer.Option(
            "--keep-recommended",
            help="For group ID(s), mark ★ recommended image KEEP and flag rest DELETE.",
        ),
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
    with _open_db(db, must_exist=True) as store:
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
                    console.print(f"[yellow]Not found in DB:[/yellow] {rich_escape(resolved)}")
                    continue
                store.set_flag(rec.id, status_val)
                console.print(f"Set [bold]{status_val.value}[/bold]: {rich_escape(resolved)}")
                changed += 1

        for gid in dismiss_group or []:
            n = store.set_group_status(gid, ReviewStatus.DISMISSED)
            console.print(f"Dismissed group #{gid} ({n} files).")
            changed += n

        if keep_recommended:
            all_groups = {g.group_id: g for g in store.get_groups()}
            for gid in keep_recommended:
                grp = all_groups.get(gid)
                if grp is None:
                    console.print(f"[yellow]Group not found:[/yellow] #{gid}")
                    continue
                for m in grp.members:
                    if m.image.id is None:
                        continue
                    st = ReviewStatus.KEEP if m.recommended_keep else ReviewStatus.DELETE
                    store.set_flag(m.image.id, st)
                    changed += 1
                console.print(f"Group #{gid}: marked ★ keeper KEEP and flagged rest DELETE.")

        if auto_exact:
            total_kept = 0
            total_flagged = 0
            for grp in store.get_groups():
                k, f = store.flag_exact_duplicates_in_group(grp.group_id)
                total_kept += k
                total_flagged += f
            console.print(
                f"Auto-flagged exact duplicates: kept [green]{total_kept}[/green], "
                f"flagged [red]{total_flagged}[/red] for deletion."
            )
            changed += total_flagged

        if changed == 0:
            console.print("[dim]No flag changes applied. Pass --delete, --keep, --auto-exact, etc.[/dim]")


@app.command()
def apply(
    db: Annotated[Path, typer.Option("--db", help="Path to SQLite database.")] = DEFAULT_DB,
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
    with _open_db(db, must_exist=True) as store:
        groups = store.get_groups()
        to_process: list[tuple[int, Path, int, int]] = []  # (group_id, path, image_id, size)
        blocked_groups: list[int] = []

        for g in groups:
            flagged_members = [m for m in g.members if m.status == ReviewStatus.DELETE]
            if not flagged_members:
                continue
            if len(flagged_members) == len(g.members) and not allow_delete_all:
                blocked_groups.append(g.group_id)
                continue
            for m in flagged_members:
                assert m.image.id is not None
                to_process.append((g.group_id, Path(m.image.path), m.image.id, m.image.file_size))

        if blocked_groups:
            console.print(
                f"[bold yellow]Safety guard:[/bold yellow] skipped group(s) {blocked_groups} "
                f"because ALL members are flagged DELETE. Keep at least one file per group "
                f"or pass [bold]--allow-delete-all[/bold]."
            )

        if not to_process:
            console.print("[dim]No files queued for deletion.[/dim]")
            return

        total_bytes = sum(sz for _, _, _, sz in to_process)
        action_label = "PERMANENT DELETE" if permanent else f"QUARANTINE -> {quarantine.resolve()}"

        table = Table(title=f"Pending actions ({action_label})")
        table.add_column("Group", justify="right")
        table.add_column("File", overflow="fold")
        table.add_column("Size", justify="right")
        for gid, fpath, _, fsize in to_process:
            exists_tag = "" if fpath.exists() else " [red](missing on disk)[/red]"
            table.add_row(f"#{gid}", f"{rich_escape(str(fpath))}{exists_tag}", format_bytes(fsize))
        console.print(table)
        console.print(
            f"Total: [bold red]{len(to_process)}[/bold red] file(s), "
            f"[bold]{format_bytes(total_bytes)}[/bold]."
        )

        if not execute:
            console.print(
                "\n[bold cyan]DRY RUN[/bold cyan] — no files were modified.\n"
                f"Re-run with [bold]imgdedup apply --execute --db {db}[/bold]"
                + (" --permanent" if permanent else f" --quarantine {quarantine}")
                + " to apply."
            )
            return

        if not yes:
            confirm_msg = (
                f"PERMANENTLY DELETE {len(to_process)} file(s) ({format_bytes(total_bytes)})?"
                if permanent
                else f"Move {len(to_process)} file(s) ({format_bytes(total_bytes)}) to {quarantine}?"
            )
            if not typer.confirm(confirm_msg, default=False):
                console.print("Cancelled.")
                raise typer.Exit(code=0)

        manifest_entries: list[dict[str, str]] = []
        q_root = quarantine.expanduser().resolve()
        if not permanent:
            q_root.mkdir(parents=True, exist_ok=True)

        applied = 0
        for gid, fpath, img_id, _ in to_process:
            if not fpath.exists():
                store.delete_image_record(img_id)
                continue

            if permanent:
                fpath.unlink()
            else:
                rel = fpath.as_posix().lstrip("/")
                dest = q_root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                # Avoid colliding if an earlier quarantine run moved same path
                if dest.exists():
                    stem = dest.stem
                    suffix = dest.suffix
                    dest = dest.with_name(f"{stem}_{int(time.time())}{suffix}")
                shutil.move(str(fpath), str(dest))
                manifest_entries.append({"original": str(fpath), "quarantined": str(dest)})

            store.delete_image_record(img_id)
            applied += 1

        if not permanent and manifest_entries:
            manifest_path = q_root / f"undo_manifest_{int(time.time())}.json"
            manifest_path.write_text(
                json.dumps({"created_at": time.time(), "files": manifest_entries}, indent=2),
                encoding="utf-8",
            )
            console.print(
                f"[green]Moved {applied} file(s) to quarantine.[/green]\n"
                f"Undo manifest written to: [bold]{manifest_path}[/bold]\n"
                f"To restore: [bold cyan]imgdedup undo {manifest_path}[/bold cyan]"
            )
        else:
            console.print(f"[green]Permanently deleted {applied} file(s).[/green]")


@app.command()
def undo(
    manifest: Annotated[
        Path,
        typer.Argument(help="Path to a quarantine undo_manifest_*.json file."),
    ],
) -> None:
    """Restore quarantined files back to their original locations."""
    mpath = manifest.expanduser().resolve()
    if not mpath.exists():
        console.print(f"[red]Manifest not found:[/red] {mpath}")
        raise typer.Exit(code=1)

    data = json.loads(mpath.read_text(encoding="utf-8"))
    restored = 0
    for entry in data.get("files", []):
        src = Path(entry["quarantined"])
        dst = Path(entry["original"])
        if not src.exists():
            console.print(f"[yellow]Missing in quarantine:[/yellow] {src}")
            continue
        if dst.exists():
            console.print(f"[yellow]Destination already exists, skipping:[/yellow] {dst}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        restored += 1

    console.print(f"[green]Restored {restored} file(s).[/green]")


@app.command()
def export(
    db: Annotated[Path, typer.Option("--db", help="Path to SQLite database.")] = DEFAULT_DB,
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Write JSON output to file instead of stdout."),
    ] = None,
) -> None:
    """Export complete scan results, groups, evidence, and review flags as JSON."""
    with _open_db(db, must_exist=True) as store:
        payload = json.dumps(store.export_dict(), indent=2)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
        console.print(f"[green]Exported JSON report to[/green] {output.resolve()}")
    else:
        print(payload)
