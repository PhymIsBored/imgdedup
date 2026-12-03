"""Interactive Textual TUI for reviewing duplicate groups and flagging files."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from rich.markup import escape as rich_escape
from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.events import Resize
from textual.widgets import DataTable, Footer, Header, Static
from textual.worker import get_current_worker

from imgdedup.db import DedupDB
from imgdedup.io_utils import format_bytes, is_supported_image, sanitize_for_terminal
from imgdedup.models import DuplicateGroup, GroupMember, MatchType, ReviewStatus
from imgdedup.ocr import (
    BEST_GPU_OCR_MODEL,
    DEFAULT_OCR_MODEL,
    has_hayai_deps,
    has_rapidocr,
)
from imgdedup.pipeline import run_ocr_on_groups
from imgdedup.preview import (
    DEFAULT_DIFF_MAX_DIM,
    DEFAULT_HALFBLOCK_MAX_DIM,
    DEFAULT_PREVIEW_MAX_DIM,
    ImageProtocol,
    build_diff_overlay_pil,
    compose_side_by_side_pil,
    detect_image_protocol,
    ensure_probe_seeded,
    get_foot_safe_sixel_widget_class,
    is_diff_cached,
    is_preview_cached,
    load_cached_rgb,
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


def _safe_notify(val: Any) -> str:
    """Sanitize terminal escapes and escape Rich markup before passing to `App.notify`."""
    return rich_escape(sanitize_for_terminal(str(val)))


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
    #preview-slot-left.sixel-single {
        border-right: none;
    }
    .jump-bar {
        height: 1;
        background: $boost;
        color: $accent;
        padding: 0 1;
        display: none;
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
        Binding("a", "flag_keep_current", "Keep Cur / Del Rest"),
        Binding("s", "pin_left", "Pin Left"),
        Binding("e", "flag_exact", "Auto-Exact"),
        Binding("t", "ocr_group", "OCR Grp"),
        Binding("x", "dismiss_group", "Dismiss Grp"),
        Binding("v", "cycle_preview", "View Mode"),
        Binding("r", "cycle_protocol", "Renderer"),
        Binding("f", "cycle_filter", "Filter"),
        Binding("n", "next_group", "Next Grp"),
        Binding("p", "prev_group", "Prev Grp"),
        Binding("o", "open_external_pair", "Open Pair"),
        Binding("O", "open_external_selected", "Open Selected"),
    ]

    def __init__(
        self,
        db_path: Path,
        initial_filter: str = "all",
        protocol: ImageProtocol = ImageProtocol.AUTO,
        async_preview: bool | None = None,
    ) -> None:
        super().__init__()
        self.db_path = db_path
        self.db = DedupDB(db_path)
        self.protocol: ImageProtocol = detect_image_protocol(protocol, allow_probe=True)
        self._async_preview_override: bool | None = async_preview
        self.filter_idx = (
            FILTER_MODES.index(initial_filter) if initial_filter in FILTER_MODES else 0
        )
        self.preview_idx = 0
        self.groups: list[DuplicateGroup] = []
        self.current_group_idx: int = 0
        self.current_member_idx: int = 0
        self._pinned_left_id: int | None = None
        self._jump_buffer: str = ""

        # Graphics widgets & render state tracking (avoids redundant decodes & PTY re-uploads)
        self._mounted_protocol: ImageProtocol | None = None
        self._img_left: Any = None
        self._img_right: Any = None
        self._displayed_left_key: tuple[Any, ...] | None = None
        self._displayed_right_key: tuple[Any, ...] | None = None
        self._last_rendered_key: tuple[Any, ...] | None = None
        self._render_gen: int = 0
        self._viewer_procs: list[subprocess.Popen[Any]] = []

    @property
    def _use_async_preview(self) -> bool:
        if self._async_preview_override is not None:
            return self._async_preview_override
        return not self.is_headless

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Static("", id="status-bar")
        with Horizontal(id="main-split"):
            with Vertical(id="groups-pane"):
                yield DataTable(id="groups-table", cursor_type="row")
                yield Static("", id="groups-jump-bar", classes="jump-bar", markup=False)
            with Vertical(id="right-pane"):
                with Vertical(id="members-pane"):
                    yield DataTable(id="members-table", cursor_type="row")
                    yield Static("", id="members-jump-bar", classes="jump-bar", markup=False)
                with Vertical(id="preview-pane"):
                    yield Static("", id="preview-header", markup=False)
                    with Horizontal(id="preview-graphics"):
                        yield Vertical(id="preview-slot-left", classes="preview-slot")
                        yield Vertical(id="preview-slot-right", classes="preview-slot")
                    yield Static("", id="preview-body", markup=False)
        yield Footer()

    def on_mount(self) -> None:
        gtable = self.query_one("#groups-table", DataTable)
        gtable.add_column("#", key="num")
        gtable.add_column("Type", key="type")
        gtable.add_column("N", key="count")
        gtable.add_column("Conf", key="conf")
        gtable.add_column("State", key="state")

        mtable = self.query_one("#members-table", DataTable)
        mtable.add_column("#", key="num")
        mtable.add_column("Flag", key="flag")
        mtable.add_column("Lang", key="lang")
        mtable.add_column("File", key="file")
        mtable.add_column("Res", key="res")
        mtable.add_column("Size", key="size")
        mtable.add_column("Fmt", key="fmt")
        mtable.add_column("Match", key="match")
        mtable.add_column("Conf", key="conf")

        self._reload_groups(preserve_group_id=None)
        gtable.focus()

    def on_unmount(self) -> None:
        self._render_gen += 1
        self._reap_viewer_procs()
        self._clear_graphics_images()
        self.db.close()

    def on_resize(self, _event: Resize) -> None:
        if self.protocol == ImageProtocol.HALFBLOCK and self.active_preview != "details":
            self._render_preview(force=False)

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

    def _query_filtered_groups(self) -> list[DuplicateGroup]:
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

        return self.db.get_groups(
            match_type=match_type,
            only_unreviewed=only_unrev,
            only_flagged_delete=only_flagged,
        )

    @staticmethod
    def _group_state_cell(g: DuplicateGroup) -> Text:
        del_n = g.flagged_for_delete_count
        if del_n > 0:
            return Text(f"DEL:{del_n}", style="bold red")
        if g.has_unreviewed:
            return Text("NEW", style="yellow")
        return Text("DONE", style="green")

    @staticmethod
    def _member_flag_cell(m: GroupMember) -> Text:
        badge_str, badge_style = _STATUS_BADGES[m.status]
        return Text(badge_str, style=badge_style)

    @staticmethod
    def _member_lang_cell(m: GroupMember) -> Text:
        if m.ocr is None:
            return Text("-", style="dim")
        badge = sanitize_for_terminal(m.ocr.short_badge)
        if m.ocr.is_textless or m.ocr.detected_lang == "none":
            return Text("TEXTLESS", style="bold cyan")
        if m.ocr.detected_lang == "en":
            return Text(badge, style="bold green")
        if m.ocr.detected_lang in ("mixed", "unknown"):
            return Text(badge, style="dim")
        return Text(badge, style="yellow")

    def _member_file_cell(self, m: GroupMember) -> Text:
        fname = sanitize_for_terminal(Path(m.image.path).name)
        if self._pinned_left_id is not None and m.image.id == self._pinned_left_id:
            return Text(f"[PIN] {fname}", style="bold cyan")
        return Text(fname)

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

    def _update_jump_bars(self) -> None:
        g_bar = self.query_one("#groups-jump-bar", Static)
        m_bar = self.query_one("#members-jump-bar", Static)
        if not self._jump_buffer:
            g_bar.display = False
            m_bar.display = False
            g_bar.update("")
            m_bar.update("")
            return
        gtable = self.query_one("#groups-table", DataTable)
        if gtable.has_focus:
            g_bar.update(f"Jump to group #: {self._jump_buffer}_  (Enter=go, Esc=cancel)")
            g_bar.display = True
            m_bar.display = False
            m_bar.update("")
        else:
            m_bar.update(f"Jump to image #: {self._jump_buffer}_  (Enter=go, Esc=cancel)")
            m_bar.display = True
            g_bar.display = False
            g_bar.update("")

    def _reload_groups(
        self,
        preserve_group_id: int | None = None,
        preserve_member_id: int | None = None,
        fallback_member_idx: int = 0,
    ) -> None:
        prev_grp = self._current_group()
        prev_gid = prev_grp.group_id if prev_grp else None
        prev_group_idx = self.current_group_idx

        self.groups = self._query_filtered_groups()
        gtable = self.query_one("#groups-table", DataTable)

        target_row = min(prev_group_idx, max(0, len(self.groups) - 1)) if preserve_group_id is not None else 0
        with gtable.prevent(DataTable.RowHighlighted):
            gtable.clear()
            for idx, g in enumerate(self.groups):
                if preserve_group_id is not None and g.group_id == preserve_group_id:
                    target_row = idx
                color = _TYPE_COLORS.get(g.primary_match_type, "white")
                t_label = Text(g.primary_match_type.value, style=f"bold {color}")
                gtable.add_row(
                    str(idx + 1),
                    t_label,
                    str(len(g.members)),
                    f"{g.max_confidence:.2f}",
                    self._group_state_cell(g),
                    key=str(g.group_id),
                )

            self.current_group_idx = min(target_row, max(0, len(self.groups) - 1))
            if self.groups:
                gtable.move_cursor(row=self.current_group_idx)

        new_grp = self._current_group()
        new_gid = new_grp.group_id if new_grp else None
        if new_gid != prev_gid:
            self._pinned_left_id = None

        self._populate_members(
            preserve_member_id=preserve_member_id if new_gid == prev_gid else None,
            fallback_member_idx=fallback_member_idx if new_gid == prev_gid else 0,
        )
        self._update_status_bar()

    def _populate_members(
        self,
        *,
        preserve_member_id: int | None = None,
        fallback_member_idx: int = 0,
    ) -> None:
        mtable = self.query_one("#members-table", DataTable)
        grp = self._current_group()

        with mtable.prevent(DataTable.RowHighlighted):
            mtable.clear()
            if grp is None:
                self.current_member_idx = 0
            else:
                target_idx = min(max(0, fallback_member_idx), max(0, len(grp.members) - 1))
                for idx, m in enumerate(grp.members):
                    if preserve_member_id is not None and m.image.id == preserve_member_id:
                        target_idx = idx
                    res = f"{m.image.width}x{m.image.height}"
                    size = format_bytes(m.image.file_size)
                    mt = m.best_match_type.value if m.best_match_type else "-"
                    match_cell = Text(
                        f"{mt} ({sanitize_for_terminal(m.verification_path)})",
                        style=_TYPE_COLORS.get(m.best_match_type or grp.primary_match_type, "white"),
                    )
                    mtable.add_row(
                        str(idx + 1),
                        self._member_flag_cell(m),
                        self._member_lang_cell(m),
                        self._member_file_cell(m),
                        res,
                        size,
                        Text(sanitize_for_terminal(m.image.img_format)),
                        match_cell,
                        f"{m.best_confidence:.2f}",
                        key=str(m.image.id),
                    )
                self.current_member_idx = target_idx
                if grp.members:
                    mtable.move_cursor(row=self.current_member_idx)

        self._render_preview()

    def _reference_and_selected(
        self, grp: DuplicateGroup
    ) -> tuple[GroupMember, int, GroupMember, int, bool]:
        """Return (left_member, left_num, right_member, right_num, is_pinned).

        Left defaults to member #1 unless another member is pinned with `s`.
        When cursor is on the left image itself, the right pane shows the next member.
        """
        sel_idx = min(max(0, self.current_member_idx), len(grp.members) - 1)
        sel = grp.members[sel_idx]

        ref_idx = 0
        is_pinned = False
        if self._pinned_left_id is not None:
            for idx, m in enumerate(grp.members):
                if m.image.id == self._pinned_left_id:
                    ref_idx = idx
                    is_pinned = True
                    break

        ref = grp.members[ref_idx]
        if ref.image.id == sel.image.id and len(grp.members) >= 2:
            other_idx = next(i for i, m in enumerate(grp.members) if m.image.id != ref.image.id)
            return ref, ref_idx + 1, grp.members[other_idx], other_idx + 1, is_pinned
        return ref, ref_idx + 1, sel, sel_idx + 1, is_pinned

    # ------------------------------------------------------------------
    # Graphics widget lifecycle (Kitty TGP / Sixel) with clean fallback
    # ------------------------------------------------------------------
    def _clear_graphics_images(self) -> None:
        self._displayed_left_key = None
        self._displayed_right_key = None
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
        """Mount or reuse Kitty (`TGPImage`) or Foot-safe Sixel (`SixelImage`) widgets."""
        if (
            self._mounted_protocol == self.protocol
            and self._img_left is not None
            and self._img_right is not None
        ):
            return self._img_left, self._img_right

        ensure_probe_seeded()
        if self.protocol == ImageProtocol.KITTY:
            from textual_image.widget import TGPImage

            widget_cls: Any = TGPImage
        else:
            widget_cls = get_foot_safe_sixel_widget_class()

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

    @staticmethod
    def _format_preview_header(
        *,
        mode: str,
        proto_tag: str,
        ref: GroupMember,
        ref_num: int,
        sel: GroupMember,
        sel_num: int,
        is_pinned: bool,
        align_note: str = "",
    ) -> str:
        left_name = sanitize_for_terminal(Path(ref.image.path).name)
        right_name = sanitize_for_terminal(Path(sel.image.path).name)
        left_lang = (
            f" [{sanitize_for_terminal(ref.ocr.short_badge)}]" if ref.ocr is not None else ""
        )
        right_lang = (
            f" [{sanitize_for_terminal(sel.ocr.short_badge)}]" if sel.ocr is not None else ""
        )
        safe_note = sanitize_for_terminal(align_note)
        pin_tag = " [PINNED]" if is_pinned else ""
        if mode == "diff":
            return (
                f"[DIFF · {proto_tag}] Left: #{ref_num}{pin_tag} {left_name}{left_lang}  |  "
                f"Right: Diff vs #{sel_num} {right_name}{right_lang} "
                f"(red=edited pixels, blue=caption/crop) [{safe_note}]"
            )
        if ref.image.id == sel.image.id:
            return f"[SINGLE · {proto_tag}] #{ref_num}{pin_tag} {left_name}{left_lang}"
        return (
            f"[SIDE-BY-SIDE · {proto_tag}] Left: #{ref_num}{pin_tag} {left_name}{left_lang} "
            f"({ref.image.width}x{ref.image.height})  |  "
            f"Right: #{sel_num} {right_name}{right_lang} ({sel.image.width}x{sel.image.height})"
        )

    def _compute_preview_payload(
        self,
        ref: GroupMember,
        sel: GroupMember,
        mode: str,
        protocol: ImageProtocol,
        avail_cols: int,
        avail_rows: int,
    ) -> dict[str, Any]:
        """Decode images / compute diff overlay (thread-safe, backed by LRU caches)."""
        if protocol in (ImageProtocol.KITTY, ImageProtocol.SIXEL):
            pil_left = load_preview_pil(ref.image.path, max_dim=DEFAULT_PREVIEW_MAX_DIM)
            if mode == "diff":
                pil_right, align_note = build_diff_overlay_pil(
                    ref.image.path, sel.image.path, max_dim=DEFAULT_DIFF_MAX_DIM
                )
            elif ref.image.id == sel.image.id:
                pil_right = None
                align_note = ""
            else:
                pil_right = load_preview_pil(sel.image.path, max_dim=DEFAULT_PREVIEW_MAX_DIM)
                align_note = ""

            sixel_combined: Any = None
            if protocol == ImageProtocol.SIXEL:
                sixel_combined = (
                    compose_side_by_side_pil(pil_left, pil_right)
                    if pil_right is not None
                    else pil_left
                )
            return {
                "kind": "graphics",
                "pil_left": pil_left,
                "pil_right": pil_right,
                "sixel_combined": sixel_combined,
                "align_note": align_note,
            }

        if mode == "diff":
            rendered, align_note = render_diff_preview(
                ref.image.path, sel.image.path, cols=avail_cols, rows=avail_rows
            )
            return {"kind": "halfblock", "rendered": rendered, "align_note": align_note}
        if ref.image.id == sel.image.id:
            rendered = render_single_preview(ref.image.path, cols=avail_cols, rows=avail_rows)
            return {"kind": "halfblock", "rendered": rendered, "align_note": ""}
        rendered = render_side_by_side(
            ref.image.path, sel.image.path, cols=avail_cols, rows=avail_rows
        )
        return {"kind": "halfblock", "rendered": rendered, "align_note": ""}

    def _ensure_sixel_repainted(self, gen: int) -> None:
        """Force a settled Sixel repaint after Textual finishes async recompose/layout."""
        if gen != self._render_gen or self.protocol != ImageProtocol.SIXEL:
            return
        if self.active_preview == "details" or self._img_left is None:
            return
        graphics = self.query_one("#preview-graphics", Horizontal)
        if not graphics.display:
            return
        self._img_left.refresh(layout=True)
        for child in self._img_left.children:
            child.refresh()

    def _apply_graphics_payload(
        self,
        gen: int,
        payload: dict[str, Any],
        ref: GroupMember,
        ref_num: int,
        sel: GroupMember,
        sel_num: int,
        is_pinned: bool,
        mode: str,
    ) -> None:
        header = self.query_one("#preview-header", Static)
        graphics = self.query_one("#preview-graphics", Horizontal)
        body = self.query_one("#preview-body", Static)
        slot_left = self.query_one("#preview-slot-left", Vertical)
        slot_right = self.query_one("#preview-slot-right", Vertical)

        was_hidden = not graphics.display
        proto_changed = self._mounted_protocol != self.protocol
        img_left, img_right = self._ensure_graphics_widgets()
        proto_tag = self.protocol.value.upper()

        header.update(
            self._format_preview_header(
                mode=mode,
                proto_tag=proto_tag,
                ref=ref,
                ref_num=ref_num,
                sel=sel,
                sel_num=sel_num,
                is_pinned=is_pinned,
                align_note=payload["align_note"],
            )
        )
        # Unhide graphics container BEFORE assigning Sixel images so layout dimensions
        # are valid when SixelImage recomposes its child widget.
        body.display = False
        graphics.display = True

        if self.protocol == ImageProtocol.SIXEL:
            slot_left.add_class("sixel-single")
            slot_right.display = False
            if self._displayed_right_key is not None or img_right.image is not None:
                img_right.image = None
                self._displayed_right_key = None

            sixel_img = payload.get("sixel_combined")
            if sixel_img is None:
                pil_left = payload["pil_left"]
                pil_right = payload["pil_right"]
                sixel_img = (
                    compose_side_by_side_pil(pil_left, pil_right)
                    if pil_right is not None
                    else pil_left
                )
                payload["sixel_combined"] = sixel_img

            sixel_key = (ref.image.id, sel.image.id, is_pinned, mode, self.protocol)
            if was_hidden or proto_changed or sixel_key != self._displayed_left_key:
                img_left.image = sixel_img
                self._displayed_left_key = sixel_key
                self.call_after_refresh(self._ensure_sixel_repainted, gen)
            return

        # Kitty TGP: independent dual widgets with unchanged-left-pane skipping
        slot_left.remove_class("sixel-single")
        left_key = (ref.image.id, "img", self.protocol)
        if left_key != self._displayed_left_key:
            img_left.image = payload["pil_left"]
            self._displayed_left_key = left_key

        pil_right = payload["pil_right"]
        if pil_right is None:
            slot_right.display = False
            if self._displayed_right_key is not None:
                img_right.image = None
                self._displayed_right_key = None
        else:
            slot_right.display = True
            right_key = (ref.image.id, sel.image.id, mode, self.protocol)
            if right_key != self._displayed_right_key:
                img_right.image = pil_right
                self._displayed_right_key = right_key

    def _apply_halfblock_payload(
        self,
        payload: dict[str, Any],
        ref: GroupMember,
        ref_num: int,
        sel: GroupMember,
        sel_num: int,
        is_pinned: bool,
        mode: str,
    ) -> None:
        header = self.query_one("#preview-header", Static)
        body = self.query_one("#preview-body", Static)
        self._show_text_preview()
        header.update(
            self._format_preview_header(
                mode=mode,
                proto_tag="HALFBLOCK",
                ref=ref,
                ref_num=ref_num,
                sel=sel,
                sel_num=sel_num,
                is_pinned=is_pinned,
                align_note=payload["align_note"],
            )
        )
        body.update(payload["rendered"])

    def _apply_preview_result(
        self,
        gen: int,
        render_key: tuple[Any, ...],
        payload: dict[str, Any] | None,
        error: Exception | None,
        ref: GroupMember,
        ref_num: int,
        sel: GroupMember,
        sel_num: int,
        is_pinned: bool,
        mode: str,
        avail_cols: int,
        avail_rows: int,
    ) -> None:
        if gen != self._render_gen:
            return

        header = self.query_one("#preview-header", Static)
        body = self.query_one("#preview-body", Static)
        left_name = sanitize_for_terminal(Path(ref.image.path).name)
        right_name = sanitize_for_terminal(Path(sel.image.path).name)

        if error is not None or payload is None:
            self._last_rendered_key = None
            self._show_text_preview()
            header.update(f"Preview unavailable: {left_name} vs {right_name}")
            body.update(f"Error rendering preview: {sanitize_for_terminal(str(error))}")
            return

        try:
            if payload["kind"] == "graphics":
                try:
                    self._apply_graphics_payload(
                        gen, payload, ref, ref_num, sel, sel_num, is_pinned, mode
                    )
                    self._last_rendered_key = render_key
                    self._schedule_group_prefetch()
                    return
                except Exception as exc:
                    # Graceful runtime fallback: Kitty -> Sixel -> Half-block
                    if self.protocol == ImageProtocol.KITTY:
                        self.protocol = ImageProtocol.SIXEL
                        self.notify(
                            f"Kitty rendering failed ({_safe_notify(exc)}); falling back to Sixel.",
                            severity="warning",
                        )
                        try:
                            self._update_status_bar()
                            self._apply_graphics_payload(
                                gen, payload, ref, ref_num, sel, sel_num, is_pinned, mode
                            )
                            self._last_rendered_key = (
                                ref.image.id,
                                sel.image.id,
                                is_pinned,
                                mode,
                                self.protocol,
                            )
                            self._schedule_group_prefetch()
                            return
                        except Exception as exc2:
                            self.protocol = ImageProtocol.HALFBLOCK
                            self.notify(
                                f"Sixel rendering failed ({_safe_notify(exc2)}); falling back to Half-block.",
                                severity="warning",
                            )
                            self._update_status_bar()
                    else:
                        self.protocol = ImageProtocol.HALFBLOCK
                        self.notify(
                            f"Sixel rendering failed ({_safe_notify(exc)}); falling back to Half-block.",
                            severity="warning",
                        )
                        self._update_status_bar()

                # Render half-block fallback synchronously (images are already in RGB cache!)
                hb_payload = self._compute_preview_payload(
                    ref, sel, mode, ImageProtocol.HALFBLOCK, avail_cols, avail_rows
                )
                self._apply_halfblock_payload(
                    hb_payload, ref, ref_num, sel, sel_num, is_pinned, mode
                )
                self._last_rendered_key = (
                    ref.image.id,
                    sel.image.id,
                    is_pinned,
                    mode,
                    ImageProtocol.HALFBLOCK,
                    avail_cols,
                    avail_rows,
                )
                self._schedule_group_prefetch()
                return

            self._apply_halfblock_payload(payload, ref, ref_num, sel, sel_num, is_pinned, mode)
            self._last_rendered_key = render_key
            self._schedule_group_prefetch()
        except Exception as exc:
            self._last_rendered_key = None
            self._show_text_preview()
            header.update(f"Preview unavailable: {left_name} vs {right_name}")
            body.update(f"Error rendering preview: {sanitize_for_terminal(str(exc))}")

    @work(thread=True, exclusive=True, group="preview")
    def _load_preview_worker(
        self,
        gen: int,
        render_key: tuple[Any, ...],
        ref: GroupMember,
        ref_num: int,
        sel: GroupMember,
        sel_num: int,
        is_pinned: bool,
        mode: str,
        protocol: ImageProtocol,
        avail_cols: int,
        avail_rows: int,
    ) -> None:
        worker = get_current_worker()
        if worker.is_cancelled or gen != self._render_gen or not self.is_running:
            return
        payload: dict[str, Any] | None = None
        err: Exception | None = None
        try:
            payload = self._compute_preview_payload(
                ref, sel, mode, protocol, avail_cols, avail_rows
            )
        except Exception as exc:
            err = exc

        if worker.is_cancelled or gen != self._render_gen or not self.is_running:
            return

        try:
            self.call_from_thread(
                self._apply_preview_result,
                gen,
                render_key,
                payload,
                err,
                ref,
                ref_num,
                sel,
                sel_num,
                is_pinned,
                mode,
                avail_cols,
                avail_rows,
            )
        except RuntimeError:
            # App exited between is_running check and call_from_thread dispatch
            return

    def _schedule_group_prefetch(self) -> None:
        if not self._use_async_preview:
            return
        grp = self._current_group()
        if grp is None:
            return
        paths_to_warm: list[str] = [m.image.path for m in grp.members]
        # Also warm the first two images of the next group so 'n' feels snappy
        if self.current_group_idx + 1 < len(self.groups):
            next_grp = self.groups[self.current_group_idx + 1]
            paths_to_warm.extend(m.image.path for m in next_grp.members[:2])
        max_dim = (
            DEFAULT_PREVIEW_MAX_DIM
            if self.protocol in (ImageProtocol.KITTY, ImageProtocol.SIXEL)
            else DEFAULT_HALFBLOCK_MAX_DIM
        )
        self._prefetch_worker(paths_to_warm, max_dim)

    @work(thread=True, exclusive=True, group="prefetch")
    def _prefetch_worker(self, paths: list[str], max_dim: int) -> None:
        worker = get_current_worker()
        for p in paths:
            if worker.is_cancelled or not self.is_running:
                return
            if not is_preview_cached(p, max_dim=max_dim):
                try:
                    load_cached_rgb(p, max_dim=max_dim)
                except Exception:
                    continue

    def _is_pair_warm(self, ref: GroupMember, sel: GroupMember, mode: str) -> bool:
        if self.protocol in (ImageProtocol.KITTY, ImageProtocol.SIXEL):
            if not is_preview_cached(ref.image.path, max_dim=DEFAULT_PREVIEW_MAX_DIM):
                return False
            if mode == "diff":
                return is_diff_cached(
                    ref.image.path, sel.image.path, max_dim=DEFAULT_DIFF_MAX_DIM
                )
            if ref.image.id == sel.image.id:
                return True
            return is_preview_cached(sel.image.path, max_dim=DEFAULT_PREVIEW_MAX_DIM)

        if not is_preview_cached(ref.image.path, max_dim=DEFAULT_HALFBLOCK_MAX_DIM):
            return False
        if mode == "diff":
            return is_diff_cached(
                ref.image.path, sel.image.path, max_dim=DEFAULT_HALFBLOCK_MAX_DIM
            )
        if ref.image.id == sel.image.id:
            return True
        return is_preview_cached(sel.image.path, max_dim=DEFAULT_HALFBLOCK_MAX_DIM)

    def _render_details_view(self, grp: DuplicateGroup) -> None:
        header = self.query_one("#preview-header", Static)
        body = self.query_one("#preview-body", Static)
        self._show_text_preview()
        header.update(
            f"Group #{grp.group_id} ({grp.primary_match_type.value}) — Full Paths & Verification Details"
        )
        lines: list[str] = []
        for idx, m in enumerate(grp.members, start=1):
            pin_tag = " [PIN]" if (self._pinned_left_id == m.image.id) else ""
            bar_tag = " [caption-bar]" if m.image.has_caption_bar else ""
            safe_path = sanitize_for_terminal(m.image.path)
            safe_fmt = sanitize_for_terminal(m.image.img_format)
            ocr_tag = f" [{sanitize_for_terminal(m.ocr.short_badge)}]" if m.ocr is not None else ""
            lines.append(
                f"#{idx}{pin_tag} [{m.status.value.upper()}]{ocr_tag} {safe_path}\n"
                f"    {m.image.width}x{m.image.height} {safe_fmt} "
                f"{format_bytes(m.image.file_size)} | profile={m.image.profile.value}{bar_tag}"
            )
            if m.flag_note:
                lines.append(f"    Flag note: {sanitize_for_terminal(m.flag_note)}")
            if m.ocr is not None:
                safe_backend = sanitize_for_terminal(m.ocr.backend_id)
                if m.ocr.is_textless or m.ocr.detected_lang == "none":
                    lines.append(
                        f"    OCR: TEXTLESS (boxes={m.ocr.text_box_count}, backend={safe_backend})"
                    )
                else:
                    scores_str = ", ".join(
                        f"{sanitize_for_terminal(k)}:{v:.2f}"
                        for k, v in sorted(m.ocr.lang_scores.items(), key=lambda kv: -kv[1])[:4]
                    )
                    score_part = f", scores=[{scores_str}]" if scores_str else ""
                    lines.append(
                        f"    OCR: {sanitize_for_terminal(m.ocr.short_badge)} "
                        f"(boxes={m.ocr.text_box_count}, words={m.ocr.word_count}, "
                        f"backend={safe_backend}{score_part})"
                    )
                    if m.ocr.full_text:
                        snippet = sanitize_for_terminal(
                            " ".join(m.ocr.full_text.splitlines())
                        )
                        if len(snippet) > 220:
                            snippet = snippet[:217] + "..."
                        lines.append(f"    Text: {snippet}")
            else:
                lines.append("    OCR: not scanned yet (press 't' to run OCR on this group)")
        lines.append("\nPairwise evidence:")
        for p in grp.pairs:
            safe_vp = sanitize_for_terminal(p.verification_path)
            safe_det = sanitize_for_terminal(json.dumps(p.details, sort_keys=True))
            lines.append(
                f"  ({p.id_a} <-> {p.id_b}) {p.match_type.value} "
                f"conf={p.confidence:.3f} via {safe_vp}\n"
                f"    {safe_det}"
            )
        body.update("\n".join(lines))

    def _render_preview(self, *, force: bool = False) -> None:
        header = self.query_one("#preview-header", Static)
        body = self.query_one("#preview-body", Static)
        grp = self._current_group()
        if grp is None:
            self._render_gen += 1
            self._last_rendered_key = None
            self._show_text_preview()
            header.update("No duplicate groups match the current filter.")
            body.update("Press 'f' to cycle filters or 'q' to quit.")
            return

        mode = self.active_preview
        if mode == "details":
            self._render_gen += 1
            self._last_rendered_key = ("details", grp.group_id)
            self._render_details_view(grp)
            return

        ref, ref_num, sel, sel_num, is_pinned = self._reference_and_selected(grp)
        pane = self.query_one("#preview-pane", Vertical)
        if pane.size.width > 0:
            avail_cols = (
                max(8, pane.size.width - 4)
                if pane.size.width > 12
                else max(4, pane.size.width - 2)
            )
        else:
            avail_cols = 40
        if pane.size.height > 0:
            avail_rows = (
                max(4, pane.size.height - 5)
                if pane.size.height > 9
                else max(3, pane.size.height - 2)
            )
        else:
            avail_rows = 10

        if self.protocol == ImageProtocol.HALFBLOCK:
            render_key: tuple[Any, ...] = (
                ref.image.id,
                sel.image.id,
                is_pinned,
                mode,
                self.protocol,
                avail_cols,
                avail_rows,
            )
        else:
            render_key = (ref.image.id, sel.image.id, is_pinned, mode, self.protocol)

        if not force and render_key == self._last_rendered_key:
            return

        self._render_gen += 1
        gen = self._render_gen

        # Fast synchronous path when cache is warm (or in headless test mode)
        if not self._use_async_preview or self._is_pair_warm(ref, sel, mode):
            payload: dict[str, Any] | None = None
            err: Exception | None = None
            try:
                payload = self._compute_preview_payload(
                    ref, sel, mode, self.protocol, avail_cols, avail_rows
                )
            except Exception as exc:
                err = exc
            self._apply_preview_result(
                gen,
                render_key,
                payload,
                err,
                ref,
                ref_num,
                sel,
                sel_num,
                is_pinned,
                mode,
                avail_cols,
                avail_rows,
            )
            return

        # Cache miss in interactive mode: keep UI responsive and decode in background worker
        left_name = sanitize_for_terminal(Path(ref.image.path).name)
        right_name = sanitize_for_terminal(Path(sel.image.path).name)
        header.update(
            f"[LOADING · {self.protocol.value.upper()}] #{ref_num} {left_name}  |  "
            f"#{sel_num} {right_name}..."
        )
        self._load_preview_worker(
            gen,
            render_key,
            ref,
            ref_num,
            sel,
            sel_num,
            is_pinned,
            mode,
            self.protocol,
            avail_cols,
            avail_rows,
        )

    # ------------------------------------------------------------------
    # Vim-style `<digits><Enter>` jump handling
    # ------------------------------------------------------------------
    def _execute_jump(self, number: int) -> None:
        gtable = self.query_one("#groups-table", DataTable)
        mtable = self.query_one("#members-table", DataTable)

        if gtable.has_focus:
            count = len(self.groups)
            if count == 0:
                return
            if not (1 <= number <= count):
                self.notify(f"No group #{number} (valid: 1..{count}).", severity="warning")
                return
            target_idx = number - 1
            with gtable.prevent(DataTable.RowHighlighted):
                gtable.move_cursor(row=target_idx)
            if target_idx != self.current_group_idx:
                self.current_group_idx = target_idx
                self._pinned_left_id = None
                self._populate_members(fallback_member_idx=0)
            return

        grp = self._current_group()
        if grp is None or not grp.members:
            return
        count = len(grp.members)
        if not (1 <= number <= count):
            self.notify(f"No image #{number} in this group (valid: 1..{count}).", severity="warning")
            return
        target_idx = number - 1
        with mtable.prevent(DataTable.RowHighlighted):
            mtable.move_cursor(row=target_idx)
        if target_idx != self.current_member_idx:
            self.current_member_idx = target_idx
            self._render_preview()

    def on_key(self, event: events.Key) -> None:
        char = event.character
        if char is not None and char.isdigit() and char.isascii():
            if not self._jump_buffer and char == "0":
                return
            if len(self._jump_buffer) < 6:
                self._jump_buffer += char
                self._update_jump_bars()
            event.stop()
            event.prevent_default()
            return

        if not self._jump_buffer:
            return

        if event.key == "enter":
            target = int(self._jump_buffer)
            self._jump_buffer = ""
            self._update_jump_bars()
            event.stop()
            event.prevent_default()
            self._execute_jump(target)
        elif event.key == "backspace":
            self._jump_buffer = self._jump_buffer[:-1]
            self._update_jump_bars()
            event.stop()
            event.prevent_default()
        elif event.key == "escape":
            self._jump_buffer = ""
            self._update_jump_bars()
            event.stop()
            event.prevent_default()
        elif event.key not in ("shift", "ctrl", "alt", "meta"):
            self._jump_buffer = ""
            self._update_jump_bars()

    # ------------------------------------------------------------------
    # Table cursor events
    # ------------------------------------------------------------------
    @on(DataTable.RowHighlighted, "#groups-table")
    def _on_group_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if 0 <= event.cursor_row < len(self.groups) and event.cursor_row != self.current_group_idx:
            self.current_group_idx = event.cursor_row
            self._pinned_left_id = None
            self._populate_members(fallback_member_idx=0)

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
        self._update_jump_bars()

    def action_cycle_preview(self) -> None:
        self.preview_idx = (self.preview_idx + 1) % len(PREVIEW_MODES)
        self._update_status_bar()
        self._render_preview(force=True)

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
        self._render_preview(force=True)
        self.notify(f"Switched image renderer to {self.protocol.value.upper()}.")

    def action_cycle_filter(self) -> None:
        self.filter_idx = (self.filter_idx + 1) % len(FILTER_MODES)
        self._pinned_left_id = None
        self._reload_groups(preserve_group_id=None)

    def action_next_group(self) -> None:
        if not self.groups:
            return
        next_idx = min(len(self.groups) - 1, self.current_group_idx + 1)
        if next_idx == self.current_group_idx:
            return
        self.current_group_idx = next_idx
        self._pinned_left_id = None
        gtable = self.query_one("#groups-table", DataTable)
        with gtable.prevent(DataTable.RowHighlighted):
            gtable.move_cursor(row=self.current_group_idx)
        self._populate_members(fallback_member_idx=0)

    def action_prev_group(self) -> None:
        if not self.groups:
            return
        prev_idx = max(0, self.current_group_idx - 1)
        if prev_idx == self.current_group_idx:
            return
        self.current_group_idx = prev_idx
        self._pinned_left_id = None
        gtable = self.query_one("#groups-table", DataTable)
        with gtable.prevent(DataTable.RowHighlighted):
            gtable.move_cursor(row=self.current_group_idx)
        self._populate_members(fallback_member_idx=0)

    def action_pin_left(self) -> None:
        grp = self._current_group()
        member = self._current_member()
        if grp is None or member is None or member.image.id is None:
            return
        fname = _safe_notify(Path(member.image.path).name)
        if self._pinned_left_id == member.image.id:
            self._pinned_left_id = None
            self.notify("Unpinned left comparison image (defaulting to #1).")
        else:
            self._pinned_left_id = member.image.id
            self.notify(f"Pinned #{self.current_member_idx + 1} ({fname}) as left comparison image.")

        # Update file cells in place (preserves cursor & avoids table flicker)
        mtable = self.query_one("#members-table", DataTable)
        for m in grp.members:
            if m.image.id is not None:
                mtable.update_cell(str(m.image.id), "file", self._member_file_cell(m))
        self._render_preview(force=True)

    def _refresh_after_flag(self) -> None:
        prev_grp = self._current_group()
        prev_member = self._current_member()
        gid = prev_grp.group_id if prev_grp else None
        mid = prev_member.image.id if prev_member else None
        midx = self.current_member_idx

        new_groups = self._query_filtered_groups()
        same_group_order = [g.group_id for g in new_groups] == [g.group_id for g in self.groups]
        new_grp = (
            new_groups[self.current_group_idx]
            if same_group_order and 0 <= self.current_group_idx < len(new_groups)
            else None
        )
        same_members = (
            prev_grp is not None
            and new_grp is not None
            and [m.image.id for m in new_grp.members] == [m.image.id for m in prev_grp.members]
        )

        if same_group_order and same_members and new_grp is not None:
            # Fast in-place update: preserves exact cursor row, scroll offset, focus, and skips preview decode!
            self.groups = new_groups
            gtable = self.query_one("#groups-table", DataTable)
            mtable = self.query_one("#members-table", DataTable)
            gtable.update_cell(str(new_grp.group_id), "state", self._group_state_cell(new_grp))
            for m in new_grp.members:
                if m.image.id is not None:
                    mtable.update_cell(str(m.image.id), "flag", self._member_flag_cell(m))
                    mtable.update_cell(str(m.image.id), "lang", self._member_lang_cell(m))
            self._update_status_bar()
            if self.active_preview == "details":
                self._render_details_view(new_grp)
            return

        # Filtered group membership changed -> rebuild tables cleanly preserving position
        self._reload_groups(
            preserve_group_id=gid,
            preserve_member_id=mid,
            fallback_member_idx=midx,
        )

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

    def action_flag_keep_current(self) -> None:
        grp = self._current_group()
        current = self._current_member()
        if grp is None or current is None or current.image.id is None:
            return
        flagged_others = 0
        for m in grp.members:
            if m.image.id is None:
                continue
            if m.image.id == current.image.id:
                self.db.set_flag(m.image.id, ReviewStatus.KEEP)
            else:
                self.db.set_flag(m.image.id, ReviewStatus.DELETE)
                flagged_others += 1
        fname = _safe_notify(Path(current.image.path).name)
        self.notify(
            f"Group #{grp.group_id}: kept #{self.current_member_idx + 1} ({fname}), "
            f"flagged {flagged_others} other(s) for DELETE."
        )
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

    def action_ocr_group(self) -> None:
        """Run OCR on demand for all members of the active group."""
        grp = self._current_group()
        if grp is None:
            return
        if not has_rapidocr():
            self.notify(
                "OCR dependencies not installed (run inside nix develop .#ocr, .#dl, or .#dl-cuda).",
                severity="warning",
            )
            return

        from imgdedup.verify_dl import has_gpu_accelerator

        ocr_model = (
            BEST_GPU_OCR_MODEL
            if (has_hayai_deps() and has_gpu_accelerator())
            else DEFAULT_OCR_MODEL
        )
        self.notify(f"Running OCR ({_safe_notify(ocr_model)}) on Group #{grp.group_id}...")
        self._ocr_group_worker(grp.group_id, ocr_model)

    @work(thread=True, exclusive=True, group="ocr")
    def _ocr_group_worker(self, group_id: int, ocr_model: str) -> None:
        worker = get_current_worker()
        if worker.is_cancelled or not self.is_running:
            return
        err: Exception | None = None
        result_tuple: tuple[str, int, int, int] | None = None
        try:
            with DedupDB(self.db_path) as worker_db:
                result_tuple = run_ocr_on_groups(
                    worker_db,
                    ocr_model=ocr_model,
                    group_ids=[group_id],
                    strict_backend=True,
                )
        except Exception as exc:
            err = exc

        if worker.is_cancelled or not self.is_running:
            return
        try:
            self.call_from_thread(self._on_ocr_group_done, group_id, result_tuple, err)
        except RuntimeError:
            return

    def _on_ocr_group_done(
        self,
        group_id: int,
        result_tuple: tuple[str, int, int, int] | None,
        err: Exception | None,
    ) -> None:
        if err is not None:
            self.notify(f"OCR failed on Group #{group_id}: {_safe_notify(err)}", severity="error")
            return
        if result_tuple is not None:
            backend, processed, cached, failed = result_tuple
            self.notify(
                f"OCR done on Group #{group_id} ({_safe_notify(backend)}): "
                f"{processed} scanned, {cached} cached, {failed} failed."
            )
        self._refresh_after_flag()
        self._render_preview(force=True)

    def action_dismiss_group(self) -> None:
        grp = self._current_group()
        if grp is None:
            return
        self.db.set_group_status(grp.group_id, ReviewStatus.DISMISSED)
        self.notify(f"Group #{grp.group_id} dismissed (no files will be deleted).")
        self._refresh_after_flag()

    def _reap_viewer_procs(self) -> None:
        alive: list[subprocess.Popen[Any]] = []
        for proc in self._viewer_procs:
            poll = getattr(proc, "poll", None)
            if callable(poll) and poll() is None:
                alive.append(proc)
        self._viewer_procs = alive

    def _spawn_viewer(self, paths: list[str]) -> None:
        self._reap_viewer_procs()
        for path in paths:
            raw_p = Path(path)
            if raw_p.is_symlink():
                self.notify(
                    f"Refusing to open symlink in viewer: {_safe_notify(raw_p.name)}",
                    severity="warning",
                )
                continue
            try:
                resolved = raw_p.resolve(strict=True)
            except OSError:
                self.notify(
                    f"File not found on disk: {_safe_notify(raw_p.name)}",
                    severity="warning",
                )
                continue
            resolved_str = str(resolved)
            if (
                not resolved.is_absolute()
                or resolved_str.startswith("-")
                or not resolved.is_file()
                or not is_supported_image(resolved)
            ):
                self.notify(
                    f"Refusing to open non-image path: {_safe_notify(raw_p.name)}",
                    severity="warning",
                )
                continue
            try:
                proc = subprocess.Popen(
                    ["xdg-open", resolved_str],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                self._viewer_procs.append(proc)
            except OSError as exc:
                self.notify(f"Could not open viewer: {_safe_notify(exc)}", severity="error")
                break

    def action_open_external_pair(self) -> None:
        grp = self._current_group()
        if grp is None:
            return
        ref, _, sel, _, _ = self._reference_and_selected(grp)
        targets = [ref.image.path]
        if sel.image.path != ref.image.path:
            targets.append(sel.image.path)
        self._spawn_viewer(targets)

    def action_open_external_selected(self) -> None:
        member = self._current_member()
        if member is None:
            return
        self._spawn_viewer([member.image.path])
