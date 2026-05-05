"""
Profile a single interferogram pair with cProfile to identify the compute bottleneck.

Usage:
    python src/profile_run.py \
        --pairs-file results/pairs.txt \
        --output-dir results/profile_out \
        --top 20 \
        --save-txt results/profile.txt
Author: Eshanta Mishra (GitHub: @eshntmshra)
"""

import argparse
import cProfile
import io
import os
import pstats
import sys

sys.path.insert(0, os.path.dirname(__file__))

from pairs_manifest import read_pairs_manifest
from process_pairs import PairTask, process_single_pair


def main():
    parser = argparse.ArgumentParser(description="Profile a single pair with cProfile (numpy backend).")
    parser.add_argument("--pairs-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top", type=int, default=20, help="Number of functions to show")
    parser.add_argument("--save-txt", help="Save profiling report to this path")
    args = parser.parse_args()

    pairs = read_pairs_manifest(args.pairs_file)
    if not pairs:
        print("No pairs found in", args.pairs_file)
        sys.exit(1)

    entry = pairs[0]
    print(f"Profiling pair: {entry.output_name}")

    task = PairTask(
        f1_path=entry.primary_path,
        f2_path=entry.secondary_path,
        output_dir=args.output_dir,
        water_mask=None,
        az_ml=20,
        r_ml=80,
        chunk_size=500,
        bbox_utm=None,
        geom_shape=None,
    )

    pr = cProfile.Profile()
    pr.enable()
    process_single_pair(task, backend="numpy")
    pr.disable()

    buf = io.StringIO()
    ps = pstats.Stats(pr, stream=buf).sort_stats("cumulative")
    ps.print_stats(args.top)
    report = buf.getvalue()
    print(report)

    if args.save_txt:
        os.makedirs(os.path.dirname(args.save_txt) or ".", exist_ok=True)
        with open(args.save_txt, "w") as f:
            f.write(report)
        print(f"Saved to {args.save_txt}")


if __name__ == "__main__":
    main()
