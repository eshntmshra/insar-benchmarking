"""
Generate interferogram pair lists from stitched SLC files.

Three modes:
  connection - Each date pairs with the next N dates (temporal baseline).
  event      - All pairs that span a specific event period.
  daterange  - All possible pairs between two dates.

Author: Eshanta Mishra (GitHub: @eshntmshra)
"""

import argparse
from pathlib import Path
import logging

from slc_utils import extract_date_token, parse_date
from pairs_manifest import PairEntry, write_pairs_manifest

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pair generation strategies
# ---------------------------------------------------------------------------

def generate_pairs_connection(slc_files, connection_level):
    """Each acquisition pairs with the next N acquisitions."""
    files = sorted(slc_files, key=lambda x: extract_date_token(x.name))
    pairs = []
    for i in range(len(files)):
        for j in range(1, connection_level + 1):
            if i + j >= len(files):
                break
            d1 = extract_date_token(files[i].name)
            d2 = extract_date_token(files[i + j].name)
            if d1 != d2:
                pairs.append((str(files[i]), str(files[i + j]), f"{d1}_{d2}.h5"))
    logger.info(f"Generated {len(pairs)} pairs (connection level {connection_level})")
    return pairs


def generate_pairs_event(slc_files, range_start, range_end, event_start, event_end):
    """Pairs that span an event: primary before event, secondary after."""
    rs, re_ = parse_date(range_start), parse_date(range_end)
    es, ee = parse_date(event_start), parse_date(event_end)

    files = sorted(slc_files, key=lambda x: extract_date_token(x.name))
    in_range = [f for f in files if rs <= parse_date(extract_date_token(f.name)) <= re_]

    before = [f for f in in_range if parse_date(extract_date_token(f.name)) < es]
    after = [f for f in in_range if parse_date(extract_date_token(f.name)) > ee]

    pairs = []
    for f1 in before:
        for f2 in after:
            d1, d2 = extract_date_token(f1.name), extract_date_token(f2.name)
            pairs.append((str(f1), str(f2), f"{d1}_{d2}.h5"))
    logger.info(f"Generated {len(pairs)} event-spanning pairs")
    return pairs


def generate_pairs_daterange(slc_files, range_start, range_end):
    """All possible pairs between two dates."""
    rs, re_ = parse_date(range_start), parse_date(range_end)

    files = sorted(slc_files, key=lambda x: extract_date_token(x.name))
    in_range = [f for f in files if rs <= parse_date(extract_date_token(f.name)) <= re_]

    pairs = []
    for i in range(len(in_range)):
        for j in range(i + 1, len(in_range)):
            d1 = extract_date_token(in_range[i].name)
            d2 = extract_date_token(in_range[j].name)
            pairs.append((str(in_range[i]), str(in_range[j]), f"{d1}_{d2}.h5"))
    logger.info(f"Generated {len(pairs)} pairs (all combinations)")
    return pairs


# ---------------------------------------------------------------------------
# Public API (for benchmark.py imports)
# ---------------------------------------------------------------------------

def run_pairs(mode, slc_dir, pairs_file, connection_level=None,
              date_range=None, event_period=None):
    """
    Generate pairs and write to file. Returns the list of pair tuples.
    """
    slc_files = list(Path(slc_dir).glob("*.h5"))
    if not slc_files:
        logger.error(f"No .h5 files in {slc_dir}")
        return []

    if mode == "connection":
        pairs = generate_pairs_connection(slc_files, connection_level)
    elif mode == "event":
        pairs = generate_pairs_event(
            slc_files, date_range[0], date_range[1], event_period[0], event_period[1]
        )
    elif mode == "daterange":
        pairs = generate_pairs_daterange(slc_files, date_range[0], date_range[1])
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if not pairs:
        logger.error("No pairs generated")
        return []

    entries = [PairEntry(f1, f2, name) for f1, f2, name in pairs]
    write_pairs_manifest(entries, pairs_file)
    logger.info(f"Saved {len(pairs)} pairs to {pairs_file}")
    return pairs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Generate interferogram pairs from stitched SLC files",
    )
    parser.add_argument("--mode", required=True, choices=["connection", "event", "daterange"])
    parser.add_argument("--slc-dir", required=True, help="Directory containing stitched .h5 files")
    parser.add_argument("--pairs-file", required=True, help="Output pairs file (tab-separated)")
    parser.add_argument("--connection-level", type=int, help="Required for --mode connection")
    parser.add_argument("--date-range", nargs=2, metavar=("START", "END"),
                        help="YYYY-MM-DD range. Required for event/daterange modes.")
    parser.add_argument("--event-period", nargs=2, metavar=("START", "END"),
                        help="YYYY-MM-DD event period. Required for --mode event.")

    args = parser.parse_args()

    if args.mode == "connection" and args.connection_level is None:
        parser.error("--mode connection requires --connection-level")
    if args.mode in ("event", "daterange") and args.date_range is None:
        parser.error(f"--mode {args.mode} requires --date-range")
    if args.mode == "event" and args.event_period is None:
        parser.error("--mode event requires --event-period")

    return args


def main():
    args = parse_arguments()
    logger.info(f"Mode: {args.mode}, SLC dir: {args.slc_dir}")

    run_pairs(
        mode=args.mode,
        slc_dir=args.slc_dir,
        pairs_file=args.pairs_file,
        connection_level=args.connection_level,
        date_range=args.date_range,
        event_period=args.event_period,
    )


if __name__ == "__main__":
    main()
