"""
Stitch Sentinel-1 burst SLCs into full-scene mosaics.

Reads burst-level CSLC .h5 files (OPERA or GSLC format — same HDF5 schema),
groups them by acquisition date, and stitches each date's bursts into a
single mosaic saved as YYYYMMDD.h5.

Uses multiprocessing to stitch multiple dates in parallel.

Author: Eshanta Mishra (GitHub: @eshntmshra)
"""

from pathlib import Path
import numpy as np
from collections import defaultdict
import h5py
import logging
import argparse
from multiprocessing import Pool
from functools import partial

from slc_utils import extract_date_token, extract_date_and_burst

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# File collection and grouping
# ---------------------------------------------------------------------------

def collect_valid_h5_files(input_dir):
    """
    Find all .h5 files with the expected HDF5 schema
    (/data/VV, /data/x_coordinates, /data/y_coordinates).
    """
    input_path = Path(input_dir)
    if not input_path.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return []

    all_files = list(input_path.rglob("*.h5"))
    logger.info(f"Found {len(all_files)} .h5 files in {input_dir}")

    valid = []
    skipped = 0
    for f in all_files:
        try:
            with h5py.File(f, "r") as hf:
                if "data" in hf and "data/x_coordinates" in hf and "data/VV" in hf:
                    valid.append(f)
                else:
                    skipped += 1
        except Exception as e:
            logger.warning(f"Could not read {f.name}: {e}")
            skipped += 1

    logger.info(f"Valid files: {len(valid)}, skipped: {skipped}")
    return valid


def remove_duplicates(h5_files):
    """Remove duplicate files (same date + burst region). Keep first occurrence."""
    groups = defaultdict(list)
    for f in h5_files:
        date, burst_id = extract_date_and_burst(f.name)
        if date and burst_id:
            groups[(date, burst_id)].append(f)
        else:
            logger.warning(f"Could not parse burst info from {f.name}, skipping")

    selected = []
    dupes = 0
    for key, files in groups.items():
        selected.append(files[0])
        if len(files) > 1:
            dupes += len(files) - 1
            logger.warning(f"Date {key[0]}, burst {key[1]}: {len(files)} duplicates, keeping first")

    if dupes:
        logger.info(f"Removed {dupes} duplicates, kept {len(selected)} unique files")
    return selected


def group_by_date(h5_files):
    """Group files by acquisition date."""
    groups = defaultdict(list)
    for f in h5_files:
        date, _ = extract_date_and_burst(f.name)
        if date:
            groups[date].append(f)
        else:
            logger.warning(f"Could not extract date from {f.name}")

    logger.info(f"Found {len(groups)} unique dates")
    for date in sorted(groups):
        logger.info(f"  {date}: {len(groups[date])} bursts")
    return groups


# ---------------------------------------------------------------------------
# Stitching logic
# ---------------------------------------------------------------------------

def compute_global_grid(h5_files):
    """
    Compute the global extent and grid dimensions from all input files.
    Returns (min_x, max_x, min_y, max_y, x_spacing, y_spacing, width, height).
    """
    all_x, all_y = [], []
    x_spacing = y_spacing = None

    for f in h5_files:
        with h5py.File(f, "r") as hf:
            all_x.append(hf["data/x_coordinates"][()])
            all_y.append(hf["data/y_coordinates"][()])
            if x_spacing is None:
                x_spacing = float(hf["data/x_spacing"][()])
                y_spacing = float(hf["data/y_spacing"][()])

    all_x = np.concatenate(all_x)
    all_y = np.concatenate(all_y)

    min_x, max_x = all_x.min(), all_x.max()
    min_y, max_y = all_y.min(), all_y.max()
    width = int(round((max_x - min_x) / x_spacing)) + 1
    height = int(round((max_y - min_y) / abs(y_spacing))) + 1

    logger.info(f"Global grid: X({min_x:.1f}, {max_x:.1f}), Y({min_y:.1f}, {max_y:.1f})")
    logger.info(f"Grid size: {width} x {height}, spacing: {x_spacing} x {y_spacing}")

    return min_x, max_x, min_y, max_y, x_spacing, y_spacing, width, height


def stitch_bursts(files, min_x, max_x, min_y, max_y, x_spacing, y_spacing, width, height):
    """Stitch burst files into a single mosaic on a global grid."""
    canvas = np.full((height, width), np.nan + 1j * np.nan, dtype=np.complex64)

    for f in files:
        with h5py.File(f, "r") as hf:
            x = hf["data/x_coordinates"][()]
            y = hf["data/y_coordinates"][()]
            data = hf["data/VV"][()]

        # Position in global grid
        x0 = int(round((x[0] - min_x) / x_spacing))
        y0 = int(round((max_y - y[0]) / abs(y_spacing)))
        y1, x1 = y0 + data.shape[0], x0 + data.shape[1]

        # Clip to bounds
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(width, x1), min(height, y1)
            data = data[: y1 - y0, : x1 - x0]

        # Place data where canvas is empty and data is valid
        canvas_slice = canvas[y0:y1, x0:x1]
        place_mask = np.isnan(canvas_slice) & ~np.isnan(data)
        np.copyto(canvas_slice, data, where=place_mask)

    global_x = np.linspace(min_x, max_x, width)
    global_y = np.linspace(max_y, min_y, height)

    valid = ~np.isnan(canvas)
    logger.info(f"Stitched: {valid.sum()} valid pixels out of {canvas.size}")
    return canvas, global_x, global_y


def save_stitched_h5(output_path, canvas, x_coords, y_coords, template_path):
    """Save stitched mosaic to HDF5, copying metadata from a template burst file."""
    with h5py.File(output_path, "w") as out_f, h5py.File(template_path, "r") as ref_f:
        g = out_f.create_group("data")
        g.create_dataset("VV", data=canvas, compression="gzip")
        g.create_dataset("x_coordinates", data=x_coords)
        g.create_dataset("y_coordinates", data=y_coords)
        g.create_dataset("x_spacing", data=ref_f["data/x_spacing"][()])
        g.create_dataset("y_spacing", data=ref_f["data/y_spacing"][()])

        if "data/projection" in ref_f:
            proj = g.create_dataset("projection", data=ref_f["data/projection"][()])
            for attr, val in ref_f["data/projection"].attrs.items():
                proj.attrs[attr] = val

    logger.info(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# Per-date worker (for multiprocessing)
# ---------------------------------------------------------------------------

def _process_one_date(date_files, output_dir, grid):
    """Stitch all bursts for a single date. Called by the multiprocessing pool."""
    date, files = date_files
    min_x, max_x, min_y, max_y, x_spacing, y_spacing, width, height = grid

    try:
        canvas, gx, gy = stitch_bursts(
            files, min_x, max_x, min_y, max_y, x_spacing, y_spacing, width, height
        )
        out_path = Path(output_dir) / f"{date}.h5"
        save_stitched_h5(out_path, canvas, gx, gy, files[0])
        return date, True
    except Exception as e:
        logger.error(f"Failed date {date}: {e}")
        return date, False


# ---------------------------------------------------------------------------
# Public API (for benchmark.py imports)
# ---------------------------------------------------------------------------

def run_stitch(input_dir, output_dir, workers=20):
    """
    Full stitch pipeline: collect files, deduplicate, group by date, stitch.
    Returns list of (date, success) tuples.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    files = collect_valid_h5_files(input_dir)
    if not files:
        return []

    files = remove_duplicates(files)
    date_groups = group_by_date(files)
    if not date_groups:
        logger.error("No valid date groups found")
        return []

    grid = compute_global_grid(files)

    worker = partial(_process_one_date, output_dir=output_dir, grid=grid)
    with Pool(processes=workers) as pool:
        results = pool.map(worker, date_groups.items())

    ok = sum(1 for _, s in results if s)
    logger.info(f"Stitching complete: {ok}/{len(results)} dates successful")
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Stitch Sentinel-1 burst SLCs into full-scene mosaics",
    )
    parser.add_argument("--input-dir", required=True, help="Directory containing burst .h5 files")
    parser.add_argument("--output-dir", required=True, help="Output directory for stitched files")
    parser.add_argument("--workers", type=int, default=20, help="Parallel workers (default: 20)")
    return parser.parse_args()


def main():
    args = parse_arguments()
    logger.info(f"Input : {args.input_dir}")
    logger.info(f"Output: {args.output_dir}")
    logger.info(f"Workers: {args.workers}")
    run_stitch(args.input_dir, args.output_dir, args.workers)


if __name__ == "__main__":
    main()
