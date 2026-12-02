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

# Fast CPU + TUI environment (lightweight)
nix develop

# Or full environment including PyTorch, timm (DINOv2), and ONNX Runtime
nix develop .#dl
```

You can also build and run directly via Nix:

```bash
nix run . -- --help
nix run .#dl -- scan ~/Pictures --dl auto
```

## Workflow: Scan → Review/Flag → Apply

1. **Scan** a directory (caches fingerprints in `.imgdedup.db` for fast re-runs):
   ```bash
   python -m imgdedup scan ~/Pictures/memes ~/Pictures/manga
   # Or tune explicitly:
   python -m imgdedup scan ~/Pictures/manga --profile manga --dl auto
   ```
2. **Review & Flag** interactively in the TUI (side-by-side preview + aligned red/blue diff heatmap showing edited text; automatically selects **Kitty graphics protocol → Sixel → Unicode half-block** fallback):
   ```bash
   python -m imgdedup review
   # Or override the terminal image renderer explicitly:
   python -m imgdedup review --protocol kitty   # auto | kitty | sixel | halfblock
   ```
   TUI shortcuts:
   - `Tab`: switch between Groups list and Files table
   - `v`: cycle preview (`side-by-side` → `diff` heatmap → `details`)
   - `r`: cycle image renderer (`kitty` → `sixel` → `halfblock`)
   - `f`: cycle filter (`all` → `unreviewed` → `edited_text` → `exact` → `reencoded` → `flagged`)
   - `d` / `k` / `u`: flag selected file `DELETE` / `KEEP` / clear
   - `a`: keep `★` recommended file, flag rest of group for `DELETE`
   - `e`: auto-flag exact byte-identical duplicates in current group
   - `x`: dismiss entire group (keep all)
   - `o`: open pair in external image viewer (`xdg-open`)
   - `q`: quit (flags persist immediately in SQLite)

   Or flag from the CLI:
   ```bash
   python -m imgdedup list
   python -m imgdedup flag --auto-exact
   python -m imgdedup status
   ```

3. **Apply** flagged deletions (dry-run by default; reversible quarantine by default):
   ```bash
   # Preview what would happen (does not touch disk)
   python -m imgdedup apply

   # Move flagged files to reversible quarantine + write undo manifest
   python -m imgdedup apply --execute

   # Restore quarantined files if you change your mind
   python -m imgdedup undo _imgdedup_quarantine/undo_manifest_<timestamp>.json

   # Or permanently delete instead of quarantine
   python -m imgdedup apply --execute --permanent
   ```

4. **Export** full JSON (groups, verification evidence, and review flags):
   ```bash
   python -m imgdedup export -o report.json
   ```
