# imgdedup

Multi-path duplicate and **edited-text image** detector with a CLI and interactive Textual TUI, designed around a safe **flag first, delete later** workflow.

Built for libraries containing:
- Exact duplicates (byte-for-byte identical)
- Re-encoded / resized copies (`.jpg`, `.png`, `.webp`, `.jxl`, `.avif`, `.heic`, etc.)
- **Memes / photos with overlaid text or added white/black caption bars**
- **Translated comics & manga pages** (same artwork with different text inside speech bubbles or over panels)

## Detection Pipeline

`imgdedup` routes image pairs through progressive stages rather than relying on a single hash:

1. **Stage 1 — Exact Hash (`exact`)**: Groups by file size and computes BLAKE3 (or SHA-256 fallback) only for size collisions.
2. **Stage 2 — Fast CPU Candidate Retrieval**: Computes 5 complementary 64-bit perceptual signatures per image (`phash_full`, `dhash_full`, `phash_center`, `phash_body` with caption bars stripped, and `phash_edge` for monochrome/manga line art) and searches with vectorized NumPy Hamming distances.
3. **Stage 3 — Fast CPU Multi-Path Verification**:
   - **Path A (Robust Patch Comparison)**: Splits aligned images into a grid, ignores flat/blank background patches (avoiding false positives on plain screenshots/white backgrounds), and scores structural + chromatic patch agreement to separate `reencoded` vs. localized `edited_text`.
   - **Path B (ORB / SIFT / AKAZE + RANSAC Alignment)**: Triggered for mismatched aspect ratios (added meme caption bars, crops) or borderline pairs. Fits a 2D similarity transform, enforces spatial inlier coverage (so shared corner watermarks don't cause false matches), warps the overlap, and re-runs robust patch verification.
4. **Stage 4 — Adaptive Deep Learning (`--dl auto | always`)**: Escalates uncertain/borderline pairs (and optionally global candidate recall via `--dl-recall`) to **DINOv2** (`timm`/`torch`) with spatial patch-token similarity, or a custom local **ONNX** embedding model (`--onnx-model`).

## Quick Start (Nix)

```bash
cd /home/finn/Projects/imgdedup

# Fast CPU + TUI environment (lightweight; exposes `imgdedup` on PATH)
nix develop

# CPU + Deep Learning environment (PyTorch, timm DINOv2, ONNX Runtime)
nix develop .#dl

# NVIDIA CUDA GPU + Deep Learning environment (PyTorch CUDA 13.2 wheel, supports RTX 50-series)
nix develop .#dl-cuda
```

> **NixOS CUDA binary cache tip:** `flake.nix` includes `cache.nixos-cuda.org` via `nixConfig`. To download prebuilt CUDA packages (avoiding local `nccl`/`libnvshmem` builds), either pass `--accept-flake-config` (if your user is in `nix.settings.trusted-users`) or add `https://cache.nixos-cuda.org` (`cache.nixos-cuda.org:74DUi4Ye579gUqzH4ziL9IyiJBlDpMRn9MBN8oNan9M=`) to your NixOS `nix.settings`.

You can also build and run directly via Nix:

```bash
nix run . -- -h
nix run .#dl -- scan ~/Pictures --best
nix run .#dl-cuda -- scan ~/Pictures --best-gpu
```

## Workflow: Scan → Review/Flag → Apply

1. **Scan** a directory (caches fingerprints in `~/.cache/imgdedup/imgdedup.db` by default; override globally with `imgdedup --db <path> <command>` or `IMGDEDUP_DB`):
   ```bash
   imgdedup scan ~/Pictures/memes ~/Pictures/manga

   # Quality presets:
   #   fast      — CPU-only
   #   balanced  — CPU + DINOv2-small auto (default)
   #   best      — DINOv2-base + DL recall + rotation + exhaustive<=250
   #   best-gpu  — DINOv2-giant-reg4 on CUDA GPU (bf16 + batched recall) + rotation + exhaustive<=250
   imgdedup scan ~/Pictures --quality fast
   imgdedup scan ~/Pictures --best
   imgdedup scan ~/Pictures --best-gpu

   # Or tune individual flags explicitly (overrides preset):
   imgdedup scan ~/Pictures/manga --profile manga --dl auto --dl-device cuda

   # List Stage 4 DL models and compare trade-offs (--full opens in pager on TTY, --json for JSON):
   imgdedup models
   imgdedup models --full
   imgdedup models --full --json
   ```
2. **Review & Flag** interactively in the TUI (side-by-side preview + aligned red/blue diff heatmap showing edited text; automatically selects **Kitty graphics protocol → Sixel → Unicode half-block** fallback):
   ```bash
   imgdedup review
   # Or override the terminal image renderer explicitly:
   imgdedup review --protocol kitty   # auto | kitty | sixel | halfblock
   ```
   TUI shortcuts:
   - `Tab`: switch between Groups list and Files table
   - `<number><Enter>`: Vim-style jump to entry `#` in the focused table (shown at the bottom of that pane; `Esc` cancels, `Backspace` edits)
   - `v`: cycle preview (`side-by-side` → `diff` heatmap → `details`)
   - `r`: cycle image renderer (`kitty` → `sixel` → `halfblock`)
   - `f`: cycle filter (`all` → `unreviewed` → `edited_text` → `exact` → `reencoded` → `flagged`)
   - `s`: pin/unpin the currently selected image as the left comparison reference
   - `d` / `k` / `u`: flag selected file `DELETE` / `KEEP` / clear (keeps cursor in place)
   - `a`: keep currently selected file, flag rest of group for `DELETE`
   - `e`: auto-flag exact byte-identical duplicates in current group
   - `x`: dismiss entire group (keep all)
   - `o`: open compared pair (left + right) in external image viewer (`xdg-open`)
   - `O` (`Shift+O`): open only the single selected image in external image viewer (`xdg-open`)
   - `q`: quit (flags persist immediately in SQLite)

   Or flag from the CLI:
   ```bash
   imgdedup list
   imgdedup flag --auto-exact
   imgdedup status
   ```

3. **Apply** flagged deletions (dry-run by default; reversible quarantine by default):
   ```bash
   # Preview what would happen (does not touch disk)
   imgdedup apply

   # Move flagged files to reversible quarantine + write undo manifest
   imgdedup apply --execute

   # Restore quarantined files if you change your mind
   imgdedup undo _imgdedup_quarantine/undo_manifest_<timestamp>.json

   # Or permanently delete instead of quarantine
   imgdedup apply --execute --permanent
   ```

4. **Export** the active state database (selected via global `--db`) as a reloadable SQLite snapshot or a JSON report:
   ```bash
   # Reloadable SQLite snapshot (pass straight back via global --db)
   imgdedup export -o backup.db
   imgdedup --db backup.db review

   # Full JSON report (groups, verification evidence, and review flags)
   imgdedup export -o report.json
   ```
