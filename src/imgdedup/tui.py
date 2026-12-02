"""Interactive Textual TUI for reviewing duplicate groups and flagging files."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.events import Resize
from textual.widgets import DataTable, Footer, Header, Static

from imgdedup.db import DedupDB
from imgdedup.io_utils import format_bytes
from imgdedup.models import DuplicateGroup, GroupMember, MatchType, ReviewStatus
from imgdedup.preview import (
    ImageProtocol,
    build_diff_overlay_pil,
    detect_image_protocol,
    ensure_probe_seeded,
    load_preview_pil,
    render_diff_preview,
    render_side_by_side,
    render_single_preview,
    textual_image_available,
)

FILTER_MODES = ("all", "unreviewed", "edited_text", "exact", "reencoded", "flagged")
PREVIEW_MODES = ("side-by-side", "diff", "details")
PROTOCOL_CYCLE = (ImageProtocol.KITTY, ImageProtocol.SIXEL, ImageProtocol.HALFBLOCK)

_TYPE_COLORS = {
    MatchType.EXACT: "green",
    MatchType.REENCODED: "cyan",
    MatchType.EDITED_TEXT: "magenta",
    MatchType.SIMILAR_VARIANT: "yellow",
}

_STATUS_BADGES = {
    ReviewStatus.UNREVIEWED: ("[   ]", "dim"),
    ReviewStatus.KEEP: ("[KEEP]", "bold green"),
    ReviewStatus.DELETE: ("[DEL ]", "bold red"),
    ReviewStatus.DISMISSED: ("[SKIP]", "dim cyan"),
}


class ReviewApp(App[None]):
    """Terminal UI for triaging image duplicate groups (flag first, delete later)."""

    TITLE = "imgdedup — Duplicate & Text-Edit Review"
    CSS = """
    Screen {
        layout: vertical;
    }
    #status-bar {
        height: 1;
        background: $boost;
        color: $text;
        padding: 0 1;
    }
    #main-split {
        height: 1fr;
    }
    #groups-pane {
        width: 34%;
        border-right: solid $primary-darken-2;
    }
    #right-pane {
        width: 66%;
        layout: vertical;
    }
    #members-pane {
        height: 40%;
        border-bottom: solid $primary-darken-2;
    }
    #preview-pane {
        height: 60%;
        padding: 0 1;
        layout: vertical;
    }
    #preview-header {
        height: auto;
        color: $text-muted;
        padding: 0 0 1 0;
    }
    #preview-graphics {
        height: 1fr;
        width: 100%;
    }
    .preview-slot {
        width: 1fr;
        height: 1fr;
        align: center middle;
        padding: 0 1;
    }
    #preview-slot-left {
        border-right: solid $primary-darken-3;
    }
    .preview-img {
        width: auto;
        height: auto;
        max-width: 100%;
        max-height: 100%;
    }
    #preview-body {
        height: 1fr;
        overflow-y: auto;
    }
    DataTable {
        height: 1fr;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("tab", "toggle_focus", "Switch Pane"),
        Binding("d", "flag_delete", "Flag DEL"),
        Binding("k", "flag_keep", "Mark KEEP"),
        Binding("u", "flag_clear", "Unflag"),
        Binding("a", "flag_keep_recommended", "Keep ★ / Del rest"),
        Binding("e", "flag_exact", "Auto-Exact"),
        Binding("x", "dismiss_group", "Dismiss Grp"),
        Binding("v", "cycle_preview", "View Mode"),
        Binding("r", "cycle_protocol", "Renderer"),
        Binding("f", "cycle_filter", "Filter"),
        Binding("n", "next_group", "Next Grp"),
        Binding("p", "prev_group", "Prev Grp"),
        Binding("o", "open_external", "Open"),
    ]

    def __init__(
        self,
        db_path: Path,
        initial_filter: str = "all",
        protocol: ImageProtocol = ImageProtocol.AUTO,
    ) -> None:
        super().__init__()
        self.db_path = db_path
        self.db = DedupDB(db_path)
        self.protocol: ImageProtocol = detect_image_protocol(protocol, allow_probe=True)
        self.filter_idx = (
            FILTER_MODES.index(initial_filter) if initial_filter in FILTER_MODES else 0
        )
        self.preview_idx = 0
        self.groups: list[DuplicateGroup] = []
        self.current_group_idx: int = 0
        self.current_member_idx: int = 0
        self._mounted_protocol: ImageProtocol | None = None
        self._img_left: Any = None
        self._img_right: Any = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Static("", id="status-bar")
        with Horizontal(id="main-split"):
            with Vertical(id="groups-pane"):
                yield DataTable(id="groups-table", cursor_type="row")
            with Vertical(id="right-pane"):
                with Vertical(id="members-pane"):
                    yield DataTable(id="members-table", cursor_type="row")
                with Vertical(id="preview-pane"):
                    yield Static("", id="preview-header", markup=False)
                    with Horizontal(id="preview-graphics"):
                        yield Vertical(id="preview-slot-left", classes="preview-slot")
                        yield Vertical(id="preview-slot-right", classes="preview-slot")
                    yield Static("", id="preview-body", markup=False)
        yield Footer()

    def on_mount(self) -> None:
        gtable = self.query_one("#groups-table", DataTable)
        gtable.add_columns("#", "Type", "N", "Conf", "State")

        mtable = self.query_one("#members-table", DataTable)
        mtable.add_columns("Flag", "File", "Res", "Size", "Fmt", "Match", "Conf")

        self._reload_groups(preserve_group_id=None)
        gtable.focus()

    def on_unmount(self) -> None:
        self._clear_graphics_images()
        self.db.close()

    def on_resize(self, _event: Resize) -> None:
        if self.protocol == ImageProtocol.HALFBLOCK and self.active_preview != "details":
            self._render_preview()

    @property
    def active_filter(self) -> str:
        return FILTER_MODES[self.filter_idx]

    @property
    def active_preview(self) -> str:
        return PREVIEW_MODES[self.preview_idx]

    def _current_group(self) -> DuplicateGroup | None:
        if 0 <= self.current_group_idx < len(self.groups):
            return self.groups[self.current_group_idx]
        return None

    def _current_member(self) -> GroupMember | None:
        grp = self._current_group()
        if grp and 0 <= self.current_member_idx < len(grp.members):
            return grp.members[self.current_member_idx]
        return None

    def _update_status_bar(self) -> None:
        summary = self.db.get_summary()
        sc = summary["member_status_counts"]
        del_bytes = format_bytes(summary["flagged_delete_bytes"])
        bar = self.query_one("#status-bar", Static)
        text = Text()
        text.append("Filter: ", style="dim")
        text.append(f"{self.active_filter.upper()}", style="bold cyan")
        text.append("  |  View: ", style="dim")
        text.append(f"{self.active_preview}", style="bold yellow")
        text.append("  |  Render: ", style="dim")
        render_color = (
            "bold green"
            if self.protocol == ImageProtocol.KITTY
            else "bold blue"
            if self.protocol == ImageProtocol.SIXEL
            else "bold white"
        )
        text.append(self.protocol.value.upper(), style=render_color)
        text.append(
            f"  |  Groups: {len(self.groups)}/{summary['total_groups']}"
            f"  |  Flagged DEL: ",
            style="dim",
        )
        text.append(f"{sc['delete']} ({del_bytes})", style="bold red")
        text.append(f"  |  KEEP: {sc['keep']}  Unreviewed: {sc['unreviewed']}", style="dim")
        bar.update(text)

    def _reload_groups(self, preserve_group_id: int | None = None) -> None:
        flt = self.active_filter
        match_type: MatchType | None = None
        only_unrev = False
        only_flagged = False

        if flt == "unreviewed":
            only_unrev = True
        elif flt == "flagged":
            only_flagged = True
        elif flt in ("edited_text", "exact", "reencoded"):
            match_type = MatchType(flt)

        self.groups = self.db.get_groups(
            match_type=match_type,
            only_unreviewed=only_unrev,
            only_flagged_delete=only_flagged,
        )

        gtable = self.query_one("#groups-table", DataTable)
        gtable.clear()

        target_row = 0
        for idx, g in enumerate(self.groups):
            if preserve_group_id is not None and g.group_id == preserve_group_id:
                target_row = idx
            color = _TYPE_COLORS.get(g.primary_match_type, "white")
            t_label = Text(g.primary_match_type.value, style=f"bold {color}")
            del_n = g.flagged_for_delete_count
            if del_n > 0:
                state = Text(f"DEL:{del_n}", style="bold red")
            elif g.has_unreviewed:
                state = Text("NEW", style="yellow")
            else:
                state = Text("DONE", style="green")
            gtable.add_row(
                str(g.group_id),
                t_label,
                str(len(g.members)),
                f"{g.max_confidence:.2f}",
                state,
                key=str(g.group_id),
            )

        self.current_group_idx = min(target_row, max(0, len(self.groups) - 1))
        if self.groups:
            gtable.move_cursor(row=self.current_group_idx)
        self._populate_members(preserve_member_idx=0)
        self._update_status_bar()

    def _populate_members(self, preserve_member_idx: int | None = None) -> None:
        mtable = self.query_one("#members-table", DataTable)
        mtable.clear()
        grp = self._current_group()
        if grp is None:
            self._render_preview()
            return

        for m in grp.members:
            badge_str, badge_style = _STATUS_BADGES[m.status]
            flag_cell = Text(badge_str, style=badge_style)
            fname = Path(m.image.path).name
            if m.recommended_keep:
                file_cell = Text(f"★ {fname}", style="bold")
            else:
                file_cell = Text(f"  {fname}")
            res = f"{m.image.width}x{m.image.height}"
            size = format_bytes(m.image.file_size)
            mt = m.best_match_type.value if m.best_match_type else "-"
            match_cell = Text(
                f"{mt} ({m.verification_path})",
                style=_TYPE_COLORS.get(m.best_match_type or grp.primary_match_type, "white"),
            )
            mtable.add_row(
                flag_cell,
                file_cell,
                res,
                size,
                m.image.img_format,
                match_cell,
                f"{m.best_confidence:.2f}",
                key=str(m.image.id),
            )

        if preserve_member_idx is None:
            self.current_member_idx = min(self.current_member_idx, len(grp.members) - 1)
        else:
            self.current_member_idx = min(preserve_member_idx, len(grp.members) - 1)
        if grp.members:
            mtable.move_cursor(row=self.current_member_idx)
        self._render_preview()

    def _reference_and_selected(self, grp: DuplicateGroup) -> tuple[GroupMember, GroupMember]:
        """Pick the reference member (recommended keeper or first) and the selected member."""
        sel = grp.members[self.current_member_idx]
        ref = next((m for m in grp.members if m.recommended_keep), grp.members[0])
        if ref.image.id == sel.image.id and len(grp.members) >= 2:
            # When cursor is on the reference image itself, compare against the next member
            other = next(m for m in grp.members if m.image.id != ref.image.id)
            return ref, other
        return ref, sel

    # ------------------------------------------------------------------
    # Graphics widget lifecycle (Kitty TGP / Sixel) with clean fallback
    # ------------------------------------------------------------------
    def _clear_graphics_images(self) -> None:
        for widget in (self._img_left, self._img_right):
            if widget is not None:
                try:
                    widget.image = None
                except Exception:
                    pass

    def _show_text_preview(self) -> None:
        self._clear_graphics_images()
        self.query_one("#preview-graphics", Horizontal).display = False
        self.query_one("#preview-body", Static).display = True

    def _ensure_graphics_widgets(self) -> tuple[Any, Any]:
        """Mount or reuse Kitty (`TGPImage`) or Sixel (`SixelImage`) widgets."""
        if (
            self._mounted_protocol == self.protocol
            and self._img_left is not None
            and self._img_right is not None
        ):
            return self._img_left, self._img_right

        # Seed default cell size if terminal wasn't probed prior to Textual startup
        ensure_probe_seeded()
        from textual_image.widget import SixelImage, TGPImage

        widget_cls = TGPImage if self.protocol == ImageProtocol.KITTY else SixelImage

        self._clear_graphics_images()
        slot_left = self.query_one("#preview-slot-left", Vertical)
        slot_right = self.query_one("#preview-slot-right", Vertical)
        slot_left.remove_children()
        slot_right.remove_children()

        img_left = widget_cls(None, classes="preview-img")
        img_right = widget_cls(None, classes="preview-img")
        slot_left.mount(img_left)
        slot_right.mount(img_right)

        self._img_left = img_left
        self._img_right = img_right
        self._mounted_protocol = self.protocol
        return img_left, img_right

    def _render_graphics_preview(
        self,
        ref: GroupMember,
        sel: GroupMember,
        mode: str,
    ) -> None:
        header = self.query_one("#preview-header", Static)
        graphics = self.query_one("#preview-graphics", Horizontal)
        body = self.query_one("#preview-body", Static)
        slot_right = self.query_one("#preview-slot-right", Vertical)

        img_left, img_right = self._ensure_graphics_widgets()
        left_name = Path(ref.image.path).name
        right_name = Path(sel.image.path).name
        proto_tag = self.protocol.value.upper()

        pil_left = load_preview_pil(ref.image.path)
        if mode == "diff":
            pil_right, align_note = build_diff_overlay_pil(ref.image.path, sel.image.path)
            slot_right.display = True
            img_left.image = pil_left
            img_right.image = pil_right
            header.update(
                f"[DIFF · {proto_tag}] Left: ★ {left_name}  |  Right: Diff vs {right_name} "
                f"(red=edited pixels, blue=caption/crop) [{align_note}]"
            )
        elif ref.image.id == sel.image.id:
            slot_right.display = False
            img_right.image = None
            img_left.image = pil_left
            header.update(f"[SINGLE · {proto_tag}] {left_name}")
        else:
            pil_right = load_preview_pil(sel.image.path)
            slot_right.display = True
            img_left.image = pil_left
            img_right.image = pil_right
            header.update(
                f"[SIDE-BY-SIDE · {proto_tag}] Left: ★ {left_name} ({ref.image.width}x{ref.image.height})"
                f"  |  Right: {right_name} ({sel.image.width}x{sel.image.height})"
            )

        body.display = False
        graphics.display = True

    def _render_halfblock_preview(
        self,
        ref: GroupMember,
        sel: GroupMember,
        mode: str,
    ) -> None:
        header = self.query_one("#preview-header", Static)
        body = self.query_one("#preview-body", Static)
        pane = self.query_one("#preview-pane", Vertical)
        avail_cols = max(40, pane.size.width - 4)
        avail_rows = max(10, pane.size.height - 5)

        self._show_text_preview()
        left_name = Path(ref.image.path).name
        right_name = Path(sel.image.path).name

        if mode == "diff":
            rendered, align_note = render_diff_preview(
                ref.image.path,
                sel.image.path,
                cols=avail_cols,
                rows=avail_rows,
            )
            header.update(
                f"[DIFF · HALFBLOCK] Left: ★ {left_name}  |  Right: Diff vs {right_name} "
                f"(red=edited pixels, blue=caption/crop) [{align_note}]"
            )
            body.update(rendered)
        elif ref.image.id == sel.image.id:
            rendered = render_single_preview(ref.image.path, cols=avail_cols, rows=avail_rows)
            header.update(f"[SINGLE · HALFBLOCK] {left_name}")
            body.update(rendered)
        else:
            rendered = render_side_by_side(
                ref.image.path,
                sel.image.path,
                cols=avail_cols,
                rows=avail_rows,
            )
            header.update(
                f"[SIDE-BY-SIDE · HALFBLOCK] Left: ★ {left_name} ({ref.image.width}x{ref.image.height})"
                f"  |  Right: {right_name} ({sel.image.width}x{sel.image.height})"
            )
            body.update(rendered)

    def _render_preview(self) -> None:
        header = self.query_one("#preview-header", Static)
        body = self.query_one("#preview-body", Static)
        grp = self._current_group()
        if grp is None:
            self._show_text_preview()
            header.update("No duplicate groups match the current filter.")
            body.update("Press 'f' to cycle filters or 'q' to quit.")
            return

        ref, sel = self._reference_and_selected(grp)
        mode = self.active_preview
        if mode == "details":
            self._show_text_preview()
            header.update(
                f"Group #{grp.group_id} ({grp.primary_match_type.value}) — Full Paths & Verification Details"
            )
            lines: list[str] = []
            for m in grp.members:
                star = "★ " if m.recommended_keep else "  "
                bar_tag = " [caption-bar]" if m.image.has_caption_bar else ""
                lines.append(
                    f"{star}[{m.status.value.upper()}] {m.image.path}\n"
                    f"    {m.image.width}x{m.image.height} {m.image.img_format} "
                    f"{format_bytes(m.image.file_size)} | profile={m.image.profile.value}{bar_tag}"
                )
            lines.append("\nPairwise evidence:")
            for p in grp.pairs:
                lines.append(
                    f"  ({p.id_a} <-> {p.id_b}) {p.match_type.value} "
                    f"conf={p.confidence:.3f} via {p.verification_path}\n"
                    f"    {json.dumps(p.details, sort_keys=True)}"
                )
            body.update("\n".join(lines))
            return

        left_name = Path(ref.image.path).name
        right_name = Path(sel.image.path).name
        try:
            if self.protocol in (ImageProtocol.KITTY, ImageProtocol.SIXEL):
                try:
                    self._render_graphics_preview(ref, sel, mode)
                    return
                except Exception as exc:
                    # Graceful runtime fallback: Kitty -> Sixel -> Half-block
                    if self.protocol == ImageProtocol.KITTY:
                        self.protocol = ImageProtocol.SIXEL
                        self.notify(
                            f"Kitty rendering failed ({exc}); falling back to Sixel.",
                            severity="warning",
                        )
                        try:
                            self._update_status_bar()
                            self._render_graphics_preview(ref, sel, mode)
                            return
                        except Exception as exc2:
                            self.protocol = ImageProtocol.HALFBLOCK
                            self.notify(
                                f"Sixel rendering failed ({exc2}); falling back to Half-block.",
                                severity="warning",
                            )
                            self._update_status_bar()
                    else:
                        self.protocol = ImageProtocol.HALFBLOCK
                        self.notify(
                            f"Sixel rendering failed ({exc}); falling back to Half-block.",
                            severity="warning",
                        )
                        self._update_status_bar()

            self._render_halfblock_preview(ref, sel, mode)
        except Exception as exc:
            self._show_text_preview()
            header.update(f"Preview unavailable: {left_name} vs {right_name}")
            body.update(f"Error rendering preview: {exc}")

    # ------------------------------------------------------------------
    # Table cursor events
    # ------------------------------------------------------------------
    @on(DataTable.RowHighlighted, "#groups-table")
    def _on_group_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if 0 <= event.cursor_row < len(self.groups) and event.cursor_row != self.current_group_idx:
            self.current_group_idx = event.cursor_row
            self._populate_members(preserve_member_idx=0)

    @on(DataTable.RowHighlighted, "#members-table")
    def _on_member_highlighted(self, event: DataTable.RowHighlighted) -> None:
        grp = self._current_group()
        if grp and 0 <= event.cursor_row < len(grp.members):
            if event.cursor_row != self.current_member_idx:
                self.current_member_idx = event.cursor_row
                self._render_preview()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def action_toggle_focus(self) -> None:
        gtable = self.query_one("#groups-table", DataTable)
        mtable = self.query_one("#members-table", DataTable)
        if gtable.has_focus:
            mtable.focus()
        else:
            gtable.focus()

    def action_cycle_preview(self) -> None:
        self.preview_idx = (self.preview_idx + 1) % len(PREVIEW_MODES)
        self._update_status_bar()
        self._render_preview()

    def action_cycle_protocol(self) -> None:
        if not textual_image_available():
            self.notify(
                "textual-image is not installed; using built-in Half-block renderer.",
                severity="warning",
            )
            return
        idx = PROTOCOL_CYCLE.index(self.protocol) if self.protocol in PROTOCOL_CYCLE else 0
        self.protocol = PROTOCOL_CYCLE[(idx + 1) % len(PROTOCOL_CYCLE)]
        self._update_status_bar()
        self._render_preview()
        self.notify(f"Switched image renderer to {self.protocol.value.upper()}.")

    def action_cycle_filter(self) -> None:
        self.filter_idx = (self.filter_idx + 1) % len(FILTER_MODES)
        self._reload_groups(preserve_group_id=None)

    def action_next_group(self) -> None:
        if not self.groups:
            return
        self.current_group_idx = min(len(self.groups) - 1, self.current_group_idx + 1)
        self.query_one("#groups-table", DataTable).move_cursor(row=self.current_group_idx)
        self._populate_members(preserve_member_idx=0)

    def action_prev_group(self) -> None:
        if not self.groups:
            return
        self.current_group_idx = max(0, self.current_group_idx - 1)
        self.query_one("#groups-table", DataTable).move_cursor(row=self.current_group_idx)
        self._populate_members(preserve_member_idx=0)

    def _refresh_after_flag(self) -> None:
        grp = self._current_group()
        gid = grp.group_id if grp else None
        midx = self.current_member_idx
        self._reload_groups(preserve_group_id=gid)
        if self._current_group() is not None:
            self._populate_members(preserve_member_idx=midx)

    def action_flag_delete(self) -> None:
        grp = self._current_group()
        member = self._current_member()
        if grp is None or member is None or member.image.id is None:
            return
        new_status = (
            ReviewStatus.UNREVIEWED
            if member.status == ReviewStatus.DELETE
            else ReviewStatus.DELETE
        )
        # Warn if flagging the last remaining non-deleted image in the group
        if new_status == ReviewStatus.DELETE:
            other_alive = sum(
                1
                for m in grp.members
                if m.image.id != member.image.id and m.status != ReviewStatus.DELETE
            )
            if other_alive == 0:
                self.notify(
                    "Warning: all files in this group are now flagged DELETE (apply guards against deleting all).",
                    severity="warning",
                )
        self.db.set_flag(member.image.id, new_status)
        self._refresh_after_flag()

    def action_flag_keep(self) -> None:
        member = self._current_member()
        if member is None or member.image.id is None:
            return
        self.db.set_flag(member.image.id, ReviewStatus.KEEP)
        self._refresh_after_flag()

    def action_flag_clear(self) -> None:
        member = self._current_member()
        if member is None or member.image.id is None:
            return
        self.db.set_flag(member.image.id, ReviewStatus.UNREVIEWED)
        self._refresh_after_flag()

    def action_flag_keep_recommended(self) -> None:
        grp = self._current_group()
        if grp is None:
            return
        for m in grp.members:
            if m.image.id is None:
                continue
            status = ReviewStatus.KEEP if m.recommended_keep else ReviewStatus.DELETE
            self.db.set_flag(m.image.id, status)
        self.notify(f"Group #{grp.group_id}: kept ★ recommended, flagged rest for DELETE.")
        self._refresh_after_flag()

    def action_flag_exact(self) -> None:
        grp = self._current_group()
        if grp is None:
            return
        kept, flagged = self.db.flag_exact_duplicates_in_group(grp.group_id)
        if flagged > 0:
            self.notify(f"Group #{grp.group_id}: kept {kept}, flagged {flagged} exact duplicate(s).")
        else:
            self.notify(f"Group #{grp.group_id}: no exact byte-identical copies found.")
        self._refresh_after_flag()

    def action_dismiss_group(self) -> None:
        grp = self._current_group()
        if grp is None:
            return
        self.db.set_group_status(grp.group_id, ReviewStatus.DISMISSED)
        self.notify(f"Group #{grp.group_id} dismissed (no files will be deleted).")
        self._refresh_after_flag()

    def action_open_external(self) -> None:
        grp = self._current_group()
        if grp is None:
            return
        ref, sel = self._reference_and_selected(grp)
        targets = [ref.image.path]
        if sel.image.path != ref.image.path:
            targets.append(sel.image.path)
        for path in targets:
            try:
                subprocess.Popen(
                    ["xdg-open", path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError as exc:
                self.notify(f"Could not open viewer: {exc}", severity="error")
                break
